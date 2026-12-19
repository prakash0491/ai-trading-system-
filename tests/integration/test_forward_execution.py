"""Forward-only timing, accounting and restart checks. No market connections."""

import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from app import paper_trial as trial
from app.backtesting.engine import BacktestEngine
from app.config import Settings
from app.paper_learning import new_book, isolated_outcome
from app.paper_service import slots
from app.strategy.signal_engine import SignalResult
from app.trading.journal import Journal
from app.economics import Fees


GRID = slots("2030-01-07")


def config():
    return Settings(
        _env_file=None,
        ENVIRONMENT="paper",
        INITIAL_CAPITAL=100000,
        MAX_RISK_PER_TRADE=250,
        DAILY_LOSS_LIMIT=500,
    )


def signal():
    return SignalResult("LONG", "test", 0.5, {}, dict(atr=2, volume=50000), None, None, None)


def bars():
    return [
        SimpleNamespace(Index=stamp, open=500.0, high=501.0, low=499.0, close=500.0, volume=50000)
        for stamp in GRID[:15]
    ]


@pytest.mark.parametrize("stress,delay", [(False, 1), (True, 2)])
def test_learning_entries_and_full_timeout(stress, delay):
    book = new_book(config(), stress)
    rows = bars()
    book.on_bar(GRID[0], rows[0])
    book.queue(signal())
    for row in rows[1:]:
        book.on_bar(row.Index, row)
    assert book.trades[0].entry_timestamp == GRID[1 + delay].isoformat()
    assert book.trades[0].holding_minutes == 60
    if not stress:
        assert isolated_outcome(config(), rows, 0, signal()) == book.trades[0].pnl


def test_pending_delay_survives_journal_restart(tmp_path):
    path = tmp_path / "events.sqlite"
    rows = bars()
    with_journal = Journal(path, config(), Fees(), "TECHNICAL", delay_bars=1)
    with_journal.bar(GRID[0], rows[0])
    with_journal.signal(signal())
    with_journal.close()
    with pytest.raises(ValueError, match="configuration"):
        Journal(path, config(), Fees(), "TECHNICAL")
    journal = Journal(path, config(), Fees(), "TECHNICAL", delay_bars=1)
    try:
        journal.bar(GRID[1], rows[1])
        assert not journal.book.position
        journal.bar(GRID[2], rows[2])
        assert journal.book.position.entry_time == GRID[2]
    finally:
        journal.close()


def observed(stamp):
    return dict(
        timestamp=stamp.isoformat(),
        symbol="RELIANCE",
        open=500.0,
        high=501.0,
        low=499.0,
        close=500.0,
        volume=50000,
        bid=500.0,
        ask=500.05,
        quote_time=(stamp + trial.STEP).isoformat(),
    )


def test_trial_rejects_missing_first_bar_and_stale_quote(tmp_path, monkeypatch):
    db = sqlite3.connect(":memory:")
    monkeypatch.setattr(trial, "now", lambda: GRID[0])
    trial.initialize(db, config(), "TECHNICAL", ["2030-01-07"])
    for stamp in GRID[1], GRID[0]:
        monkeypatch.setattr(trial, "now", lambda: stamp + trial.STEP)
        row = observed(stamp)
        if stamp == GRID[0]:
            row["quote_time"] = stamp.isoformat()
        with pytest.raises(ValueError):
            trial.capture(db, config(), tmp_path / "paper.sqlite", row)
        assert not trial.read_events(db)
    db.close()


def test_formal_trial_fills_only_after_decision(tmp_path, monkeypatch):
    db = sqlite3.connect(":memory:")
    monkeypatch.setattr(trial, "now", lambda: GRID[0])
    settings = config()
    trial.initialize(db, settings, "TECHNICAL", ["2030-01-07"])
    path = tmp_path / "paper.sqlite"
    engine = BacktestEngine(settings)
    monkeypatch.setattr(engine.signal_engine, "generate_signal", lambda *args, **kw: signal())
    for stamp in GRID[:52]:
        monkeypatch.setattr(trial, "now", lambda: stamp + trial.STEP + pd.Timedelta(seconds=3))
        trial.capture(db, settings, path, observed(stamp), engine=engine)
    result = trial.run(engine, trial.read_events(db), ["2030-01-07"], path)
    buys = [d for d in result.decisions if d["action"] == "BUY"]
    assert buys and buys[0]["timestamp"] == GRID[51].isoformat()
    # A quote available only after the 52nd bar cannot liquidate at its open.
    for stamp in GRID[52:54]:
        monkeypatch.setattr(trial, "now", lambda: stamp + trial.STEP + pd.Timedelta(seconds=3))
        event = trial.capture(db, settings, path, observed(stamp), engine=engine, halt=True)
        assert event["suspended"]
    result = trial.run(engine, trial.read_events(db), ["2030-01-07"], path)
    assert result.trades[0].exit_timestamp == GRID[54].isoformat()
    assert result.trades[0].exit_reason == "RISK_HALT"
    assert not result.pending and not result.exposure
    db.close()

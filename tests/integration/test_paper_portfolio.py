import json
import sqlite3
from dataclasses import asdict

import pandas as pd
import pytest

from app.paper_portfolio import Fleet, Portfolio
from app.paper_service import create, plan, slots
from app.strategy.signal_engine import SignalResult
from app.trading.journal import encode

GRID = slots("2030-01-07")
ROWS = {
    name: dict(open=500, close=500, low=499, high=501, volume=20000, bid=500, ask=500.05)
    for name in ("A", "B")
}


def signals():
    return [
        dict(
            symbol=s,
            minutes=5,
            signals={
                "TECHNICAL": asdict(
                    SignalResult("LONG", "EMA", 0.0, {}, dict(atr=2, volume=20000), None, None, None)
                )
            },
        )
        for s in ("B", "A")
    ]


def test_failed_model_cancels_only_affected_accounts():
    model = Portfolio(5, "CHRONOS_ONLY", 100000)
    technical = Portfolio(5, "TECHNICAL", 100000)
    initial = signals()
    for record in initial:
        record["signals"]["CHRONOS_ONLY"] = record["signals"]["TECHNICAL"]
    for book in (model, technical):
        book.step(GRID[0], ROWS, initial)
        assert book.book.pending
        book.step(GRID[1], ROWS, [dict(minutes=5, signals={}, unavailable=["chronos"])])
    assert model.halted and not model.book.pending and not model.book.position
    assert not technical.halted and technical.book.pending


def test_shared_account():
    portfolio = Portfolio(5, "TECHNICAL", 100000)
    portfolio.step(GRID[0], ROWS, signals())
    assert portfolio.symbol == "A" and portfolio.book.pending
    portfolio.step(GRID[1], ROWS, signals())
    assert not portfolio.book.position
    portfolio.step(GRID[2], ROWS, signals())
    assert portfolio.book.position and portfolio.symbol == "A"
    for stamp in GRID[3:]:
        portfolio.step(stamp, ROWS, signals())
    assert len(portfolio.book.trades) == 2
    assert all(t.symbol == "A" for t in portfolio.book.trades)
    assert not portfolio.book.position
    assert portfolio.net == round(sum(t.pnl for t in portfolio.book.trades), 2)
    assert portfolio.summary()["cash"] == 100000 + portfolio.net


def test_halt_and_no_fill_on_missing_quote():
    portfolio = Portfolio(5, "TECHNICAL", 100000)
    for stamp in GRID[:3]:
        portfolio.step(stamp, ROWS, signals())
    portfolio.step(GRID[3], {"B": ROWS["B"]}, signals(), "missed observation")
    assert portfolio.halted and portfolio.book.position
    portfolio.step(GRID[4], ROWS, signals())
    assert portfolio.book.trades[0].exit_reason == "RISK_HALT"
    assert not portfolio.book.position and not portfolio.book.pending


def test_no_position_above_default_budget():
    p = Portfolio(5, "TECHNICAL", 1000)
    for t in GRID:
        p.step(t, ROWS, signals())
    assert not p.book.trades and not p.book.pending


def test_durable_replay_and_tamper_detection(tmp_path):
    calendar = tmp_path / "calendar"
    calendar.write_text("2030-01-07")
    config = plan(calendar, ["A=1", "B=2"], GRID[0])
    root = tmp_path / "service"
    create(root, config)
    db = sqlite3.connect(root / "observations.sqlite")
    clock = [GRID[0]]
    fleet = Fleet(db, config, lambda: clock[0])
    for i, stamp in enumerate(GRID):
        clock[0] = stamp + pd.Timedelta(minutes=5, seconds=2)
        for symbol, row in ROWS.items():
            with db:
                db.execute(
                    "INSERT INTO bars VALUES (?,?,?,?)",
                    (stamp.isoformat(), symbol, "observed", encode(dict(row, close=500 + i / 100))),
                )
            assert fleet.scan() == (symbol == "B")
    assert len(fleet.books) == 16 and any(b.book.trades for b in fleet.books)
    restarted = Fleet(db, config)
    assert [b.summary() for b in fleet.books] == [b.summary() for b in restarted.books]
    assert not restarted.scan()
    with db:
        db.execute(
            "UPDATE bars SET payload=? WHERE symbol='A' AND stamp=?",
            (json.dumps(dict(ROWS["A"], close=499)), GRID[0].isoformat()),
        )
    with pytest.raises(ValueError, match="changed"):
        Fleet(db, config)
    db.close()

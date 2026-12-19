import json
import sqlite3
from threading import Event

import pandas as pd
import pytest

from app import paper_service as service
from app.market_feed import STEP
from app.paper_portfolio import Fleet


class FakeFeed:
    jwt = True

    def close(self):
        pass

    def pump(self):
        pass

    def completed(self, symbol, start, clock):
        price = 600 if symbol == "A" else 1200
        return dict(
            timestamp=start.isoformat(),
            symbol=symbol,
            open=price,
            low=price - 1,
            high=price + 2,
            close=price + start.hour / 10,
            volume=9000,
            bid=price,
            ask=price + 0.05,
            quote_time=clock().isoformat(),
        )


def test_synchronized_forward_pipeline_and_restart(tmp_path, monkeypatch):
    monkeypatch.delenv("PAPER_ENABLE_EMAIL", raising=False)
    day = "2030-01-07"
    times = service.slots(day)
    directory = tmp_path / "paper"
    path = tmp_path / "dates.txt"
    path.write_text(day)
    config = service.plan(path, ["A=1", "B=2"], times[0])
    service.create(directory, config)
    db = sqlite3.connect(directory / "observations.sqlite")
    clock = [times[0]]
    worker = service.Collector(directory, db, config, FakeFeed(), lambda: clock[0])
    for stamp in times:
        clock[0] = stamp + STEP + pd.Timedelta(seconds=2)
        worker.tick()
        worker.tick()
    assert worker.tick() is None
    db.close()
    done = Event()
    done.set()

    def decision_clock():
        return next(ticks)

    ticks = iter(t + STEP + pd.Timedelta(seconds=4) for t in times)
    service.process_portfolios(directory, done, decision_clock)
    state = json.loads((directory / "portfolios.json").read_text())
    assert len(state["books"]) == 16 and state["paper_only"]
    assert state["trades"]
    assert (directory / "dashboard.html").exists()
    report = json.loads((directory / "daily" / (day + ".json")).read_text())
    assert set(report["symbols"]) == {"A", "B"}
    service.process_portfolios(directory, done, decision_clock)
    assert state == json.loads((directory / "portfolios.json").read_text())
    with sqlite3.connect(directory / "observations.sqlite") as db:
        assert db.execute("SELECT count(*) FROM batches").fetchone()[0] == 72
        assert db.execute("SELECT count(*) FROM bars").fetchone()[0] == 144
        db.execute("DELETE FROM bars WHERE stamp=?", (times[-1].isoformat(),))
        with pytest.raises(ValueError, match="missing observations"):
            Fleet(db, config)
    db.close()


@pytest.mark.parametrize("reason", ["late decision", "manual halt", "wide quote"])
def test_forward_blocks(tmp_path, reason):
    day = "2030-01-07"
    start = service.opening(day)
    path = tmp_path / "dates"
    path.write_text(day)
    config = service.plan(path, ["A=1"], start)
    directory = tmp_path / "run"
    service.create(directory, config)
    db = sqlite3.connect(directory / "observations.sqlite")
    timestamp = start + STEP
    row = FakeFeed().completed("A", start, lambda: timestamp)
    row["received"] = timestamp.isoformat()
    if reason == "wide quote":
        row["ask"] = 670
    if reason == "late decision":
        timestamp += pd.Timedelta(seconds=31)
    with db:
        db.execute(
            "INSERT INTO bars VALUES (?,?,?,?)", (start.isoformat(), "A", "observed", json.dumps(row))
        )
    fleet = Fleet(db, config, lambda: timestamp)
    fleet.scan(halt=reason == "manual halt")
    assert all(b.halted == reason and not b.book.pending for b in fleet.books)
    assert db.execute("SELECT reason FROM alerts").fetchone()[0] == reason
    db.close()


def test_slow_inference_keeps_hard_limit(tmp_path, monkeypatch):
    path = tmp_path / "dates"
    path.write_text("2030-01-07")
    start = service.opening("2030-01-07")
    config = service.plan(path, ["A=1"], start)
    root = tmp_path / "desk"
    service.create(root, config)
    db = sqlite3.connect(root / "observations.sqlite")
    clock = lambda: start + STEP + pd.Timedelta(seconds=1)
    worker = service.Collector(root, db, config, FakeFeed(), clock)
    worker.tick()
    ticks = iter([100.0, 105.001])
    monkeypatch.setattr("app.paper_portfolio.perf_counter", lambda: next(ticks))
    fleet = Fleet(db, config, clock)
    assert fleet.scan()
    assert all(account.halted == "slow inference" for account in fleet.books)
    db.close()


def test_model_preload_failure_does_not_stop_technical_accounts(tmp_path, monkeypatch):
    monkeypatch.delenv("PAPER_ENABLE_EMAIL", raising=False)
    path = tmp_path / "dates"
    path.write_text("2030-01-07")
    start = service.opening("2030-01-07")
    config = service.plan(path, ["A=1"], start, models=True)
    root = tmp_path / "desk"
    service.create(root, config)
    monkeypatch.setattr("app.paper_signals.ChronosForecaster.load_model", lambda self: False)
    monkeypatch.setattr("app.paper_signals.TimesFMForecaster.load_model", lambda self: True)
    done = Event()
    done.set()
    service.process_portfolios(root, done)
    status = json.loads((root / "portfolios.json").read_text())
    assert len(status["books"]) == 80
    assert "unavailable: chronos" in (root / "dashboard.html").read_text(encoding="utf-8")

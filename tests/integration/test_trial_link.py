"""The live observation bridge must never replay missed history into a formal trial."""

from contextlib import closing
import sqlite3
from threading import Event

import pandas as pd
import pytest

from app import paper_service as service
from app import paper_trial
from app.forward_trial import follow_trial, settings_for
from app.paper_monitor import monitor

DAY = "2030-01-07"
GRID = service.slots(DAY)


@pytest.fixture
def linked(tmp_path, monkeypatch):
    monkeypatch.setenv("SYMBOL", "RELIANCE")
    monkeypatch.setenv("SYMBOL_TOKEN", "2885")
    monkeypatch.delenv("PAPER_ENABLE_EMAIL", raising=False)
    calendar = tmp_path / "dates"
    calendar.write_text(DAY)
    clock = [GRID[0]]
    monkeypatch.setattr(paper_trial, "now", lambda: clock[0])
    with pytest.raises(ValueError, match="token"):
        service.plan(calendar, ["RELIANCE=555"], clock[0], trial_mode="CASH")
    config = service.plan(calendar, ["RELIANCE=2885", "OTHER=2"], clock[0], trial_mode="CASH")
    root = tmp_path / "desk"
    service.create(root, config)
    done = Event()
    done.set()
    with closing(sqlite3.connect(root / "observations.sqlite")) as db:
        collector = service.Collector(root, db, config, None, lambda: clock[0])
        yield root, config, collector, clock, done


def record(collector, stamp, clock):
    clock[0] = stamp + service.STEP + pd.Timedelta(seconds=1)
    collector.store(
        [
            dict(
                symbol=symbol,
                timestamp=stamp.isoformat(),
                open=500.0,
                high=501.0,
                low=499.0,
                close=500.0,
                volume=50000,
                bid=500.0,
                ask=500.05,
                quote_time=clock[0].isoformat(),
            )
            for symbol in ["RELIANCE", "OTHER"]
        ],
        "observed",
    )


def test_link_restarts_and_reconciles_single_symbol(linked, monkeypatch):
    root, config, collector, clock, done = linked
    record(collector, GRID[0], clock)
    follow_trial(root, config, done)
    follow_trial(root, config, done)
    for stamp in GRID[1:]:
        record(collector, stamp, clock)
    # A simulated clock advances once per new capture. Production uses the actual receipt clock.
    times = iter([t + service.STEP + pd.Timedelta(seconds=2) for t in GRID[1:] for _ in range(2)])
    monkeypatch.setattr(paper_trial, "now", lambda: next(times))
    follow_trial(root, config, done)
    report = monitor(root / "trial", settings_for(config), learn=True)
    assert "No usable observations" in report["learning_paused"]
    assert report["complete_sessions"] == 1 and report["daily"][0]["bars"] == 72
    assert "Independent replay divergence" not in report["blockers"]
    assert not report["live_authorized"]
    assert (root / "trial/reports/latest.html").exists()
    with closing(sqlite3.connect(root / "trial/trial.sqlite")) as db:
        assert len(paper_trial.read_events(db)) == 72
        monkeypatch.setattr(paper_trial, "now", lambda: clock[0])
        with pytest.raises(ValueError, match="source changed"):
            paper_trial.capture(db, settings_for(config), root / "trial/paper.sqlite", {})


@pytest.mark.parametrize("reason", ["late", "missed", "modified", "halt"])
def test_link_refuses_stale_or_changed_input(linked, reason):
    root, config, collector, clock, done = linked
    if reason == "missed":
        collector.store([dict(symbol="RELIANCE", timestamp=GRID[0].isoformat())], "missed")
    else:
        record(collector, GRID[0], clock)
    if reason == "late":
        clock[0] += pd.Timedelta(minutes=5)
    if reason == "modified":
        follow_trial(root, config, done)
        with collector.db:
            collector.db.execute("UPDATE bars SET payload='{}' WHERE symbol='RELIANCE'")
    if reason == "halt":
        (root / "HALT").touch()
    follow_trial(root, config, done)
    report = monitor(root / "trial", settings_for(config))
    assert report["complete_sessions"] == 0
    assert any("Interrupted trial" in s or "Suspended" in s for s in report["blockers"])
    assert collector.db.execute("SELECT count(*) FROM alerts").fetchone()[0] >= 1


def test_worker_normal_entry_point_drains_both_ledgers(linked, monkeypatch):
    root, config, collector, clock, done = linked
    # Emulate a scheduled worker with one fresh synchronized observation in flight.
    record(collector, GRID[0], clock)
    monkeypatch.setattr(service.Collector, "tick", lambda worker: None)
    monkeypatch.setattr(service.AngelFeed, "open", lambda feed: pytest.fail("Unexpected network"))
    service.serve(root)
    service.serve(root)
    assert monitor(root / "trial", settings_for(config))["daily"][0]["bars"] == 1
    assert collector.db.execute("SELECT count(*) FROM batches").fetchone()[0] == 1
    assert (root / "dashboard.html").is_file()

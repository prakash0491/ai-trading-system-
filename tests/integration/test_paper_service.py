import json
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from app import paper_service as service

DAY = "2030-01-07"
FIRST = service.opening(DAY)
END = FIRST + service.STEP


class Source:
    jwt = True
    failed = False
    calls = 0

    def close(self):
        pass

    def pump(self):
        if self.failed:
            raise service.FeedError("failure")

    def completed(self, symbol, start, clock):
        self.calls += 1
        return dict(
            symbol=symbol,
            timestamp=start.isoformat(),
            open=200,
            high=201,
            low=199,
            close=200,
            bid=199.95,
            ask=200.05,
            volume=5000,
            quote_time=clock().isoformat(),
        )

    def candles(self, symbol, start, end):
        return {t: self.completed(symbol, t, lambda: t) for t in service.slots(str(start.date()))}


@pytest.fixture
def setup(tmp_path):
    root = tmp_path / "run"
    dates = tmp_path / "dates"
    dates.write_text(DAY)
    config = service.plan(dates, ["RELIANCE=2885"], FIRST)
    service.create(root, config)
    db = sqlite3.connect(root / "observations.sqlite")
    source = Source()
    clock = [FIRST]
    worker = service.Collector(root, db, service.load(db), source, lambda: clock[0])
    yield worker, clock
    db.close()


@pytest.mark.parametrize(
    "text", ["2026-09-21", "2030-01-05", DAY + "\n" + DAY, "", "2030-01-08\n" + DAY]
)
def test_calendar(tmp_path, text):
    dates = tmp_path / "dates"
    dates.write_text(text)
    with pytest.raises(ValueError):
        service.read_calendar(dates)


def test_restart_and_complete_day(setup):
    worker, clock = setup
    clock[0] = FIRST - pd.Timedelta(hours=2)
    assert worker.tick() == 10
    assert worker.feed.calls == 0
    for t in service.slots(DAY):
        clock[0] = t + service.STEP + pd.Timedelta(seconds=2)
        worker.tick()
        worker = service.Collector(worker.directory, worker.db, worker.config, worker.feed, worker.clock)
    assert worker.tick() is None
    assert worker.feed.calls == 72
    assert worker.db.execute("SELECT count(*) FROM bars WHERE kind='observed'").fetchone()[0] == 72


def test_feed_outage_and_pause(setup):
    w, clock = setup
    w.feed.failed = True
    assert [w.tick() for _ in range(8)] == [2, 4, 8, 16, 32, 60, 60, 60]
    w.feed.failed = False
    clock[0] = END + pd.Timedelta(seconds=2)
    (w.directory / "PAUSE").touch()
    assert w.tick() == 2 and w.feed.calls == 0
    (w.directory / "PAUSE").unlink()
    clock[0] += pd.Timedelta(minutes=5)
    w.tick()
    assert w.db.execute("SELECT kind FROM bars").fetchone()[0] == "missed"
    w.tick()
    assert w.feed.calls == 1 and w.failures == 0


def test_warmup_is_quarantined(tmp_path):
    calendar = tmp_path / "dates"
    calendar.write_text(DAY)
    history = tmp_path / "history"
    history.write_text("2030-01-04")
    root = tmp_path / "warmup"
    config = service.plan(calendar, ["RELIANCE=2885"], FIRST, history)
    service.create(root, config)
    db = sqlite3.connect(root / "observations.sqlite")
    w = service.Collector(root, db, config, Source(), lambda: FIRST - pd.Timedelta(hours=1))
    w.tick()
    assert w.db.execute("SELECT count(*) FROM bars WHERE kind='warmup'").fetchone()[0] == 72
    assert len(w.pending) == 72
    from threading import Event

    done = Event()
    done.set()
    service.process_portfolios(w.directory, done)
    assert not (w.directory / "daily").exists()
    db.close()


def test_configuration_change_is_rejected(setup):
    w, _ = setup
    changed = dict(w.config, models=True)
    with w.db:
        w.db.execute("UPDATE config SET body=?", (json.dumps(changed),))
    with pytest.raises(ValueError, match="plan changed"):
        service.load(w.db)


def test_no_history_added_after_first_decision(setup):
    w, clock = setup
    clock[0] = END + pd.Timedelta(seconds=2)
    w.tick()
    cfg = dict(w.config, history=["2030-01-04"])
    restart = service.Collector(w.directory, w.db, cfg, w.feed, w.clock)
    assert not restart.history


def test_supervisor(setup):
    w, _ = setup
    delays = []
    results = iter([1, 1, 0])
    service.supervise(w.directory, lambda cmd: SimpleNamespace(returncode=next(results)), delays.append)
    assert delays == [2, 4]
    with pytest.raises(RuntimeError):
        service.supervise(w.directory, lambda cmd: SimpleNamespace(returncode=1), delays.append)
    assert json.loads((w.directory / "health.json").read_text())["failures"] == 5


def test_calendar_holidays_and_incomplete_year(tmp_path):
    file = tmp_path / "holidays.csv"
    file.write_text("Date,Description\n08-Jan-2030,Exceptional closure\n")
    output = tmp_path / "sessions.txt"
    service.build_calendar(file, "2030-01-05", "2030-01-09", output)
    assert service.read_calendar(output) == ["2030-01-07", "2030-01-09"]
    with pytest.raises(ValueError):
        service.build_calendar(file, "2030-01-01", "2031-01-01", tmp_path / "missing")


def test_failed_login_pauses_instead_of_repeated_attempts(setup):
    worker, _ = setup

    def failure():
        raise service.LoginError("invalid")

    worker.feed.pump = failure
    worker.tick()
    assert (worker.directory / "PAUSE").exists()
    assert worker.tick() == 2
    assert worker.feed.calls == 0


@pytest.mark.parametrize(
    "bad",
    [dict(symbol="WRONG"), dict(quote_time=None), dict(quote_time=FIRST.isoformat()), dict(volume=0)],
)
def test_corrupt_feed_never_becomes_an_observation(setup, bad):
    worker, clock = setup
    clock[0] = END + pd.Timedelta(seconds=2)
    original = worker.feed.completed
    worker.feed.completed = lambda *args: dict(original(*args), **bad)
    worker.tick()
    assert not worker.seen
    clock[0] = END + pd.Timedelta(seconds=31)
    worker.tick()
    assert worker.db.execute("SELECT kind FROM bars").fetchone() == ("missed",)

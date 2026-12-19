import sqlite3

import pytest

from app.market_feed import STEP
from app.paper_portfolio import Fleet
from app.paper_service import create, plan, slots
from app.session_review import assess, daily
from app.trading.journal import encode


def test_rolling_comparison_uses_only_prior_sessions():
    import pandas as pd

    from app.session_review import experiment

    days = pd.bdate_range("2030-01-07", periods=22)
    index = pd.DatetimeIndex([t for d in days for t in slots(str(d.date()))])
    data = pd.DataFrame(
        dict(
            open=200.0,
            high=202.0,
            low=198.0,
            volume=20000.0,
            close=[200.0 + (i % 72) / 100.0 for i in range(len(index))],
        ),
        index=index,
    )
    report = experiment("A", data, [])
    assert report["frozen"]["checkpoint"] == str(days[19].date())
    assert report["adaptive"]["evaluation_days"] == 2
    assert len(report["adaptive"]["versions"]) == 3
    assert report["status"] == "RETAIN_FROZEN" and not report["live_authorized"]
    assert encode(report)


def series(value):
    return dict(
        blockers=[], daily=[dict(date=i, learned=value, learned_stress=value) for i in range(60)]
    )


def test_checkpoint_guard():
    good, bad = series(10), series(-10)
    assert assess(good, bad, {})["status"] == "PAPER_REVIEW_ONLY"
    assert assess(good, good, {})["status"] == "RETAIN_FROZEN"
    assert assess(bad, good, {})["status"] == "RETAIN_FROZEN"
    assert assess(good, bad, {"c": dict(drift=True)})["status"] == "RETAIN_FROZEN"
    good["blockers"].append("not enough trades")
    assert assess(good, bad, {})["status"] == "RETAIN_FROZEN"
    assert not assess(good, bad, {})["live_authorized"]
    bad["daily"].pop()
    with pytest.raises(ValueError):
        assess(good, bad, {})


@pytest.mark.parametrize("missed", [False, True])
def test_daily_training_and_quarantine(tmp_path, missed):
    root = tmp_path / "run"
    date = "2030-01-07"
    grid = slots(date)
    calendar = tmp_path / "days"
    calendar.write_text(date)
    config = plan(calendar, ["A=1"], grid[0])
    create(root, config)
    db = sqlite3.connect(root / "observations.sqlite")
    clock = [grid[0]]
    fleet = Fleet(db, config, lambda: clock[0])
    for i, t in enumerate(grid):
        clock[0] = t + STEP
        row = dict(
            symbol="A",
            timestamp=t.isoformat(),
            received=clock[0].isoformat(),
            quote_time=clock[0].isoformat(),
            open=200,
            high=202,
            low=198,
            close=200 + i / 100,
            bid=200,
            ask=200.05,
            volume=20000,
        )
        kind = "missed" if missed and i == 17 else "observed"
        with db:
            db.execute("INSERT INTO bars VALUES (?,?,?,?)", (t.isoformat(), "A", kind, encode(row)))
        fleet.scan()
    result = daily(root, fleet, date)
    assert (root / "review.html").exists()
    cached = daily(root, fleet, date)
    if missed:
        assert "paused" in result and not cached["symbols"]
    else:
        assert cached["symbols"]["A"]["status"] == "TRAINING"
        assert result["symbols"]["A"]["adaptive"]["evaluation_days"] == 0
    db.close()

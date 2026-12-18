import json

import numpy as np
import pytest

from app.backtesting.engine import BacktestEngine
from app.backtesting.research import interval, report
from app.config import Settings
from run_baseline_backtest_v2 import create_synthetic_data


def setup():
    frame = create_synthetic_data(n=72*6)
    dates = set(frame.index.strftime("%Y-%m-%d"))
    cfg = Settings(CHRONOS_CONTEXT_LENGTH=50, TIMESFM_CONTEXT_LENGTH=50)
    return BacktestEngine(cfg), frame, dates


def test_locked_holdout_cannot_change_development():
    engine, frame, dates = setup()
    result = report(engine, frame, dates, 1, 2, 2)
    frame.iloc[-144:, :4] *= 2
    assert report(engine, frame, dates, 1, 2, 2) == result
    assert len(result["folds"]) == 2
    assert result["folds"][0]["base"]["CASH"]["flat_days"] == 2
    for fold in result["folds"]:
        assert all(v["status"] == "NO_TRADES" for v in fold["base"].values())
    frozen = report(engine, frame, dates, 1, 2, 2, "CHRONOS_ONLY")
    assert frozen["folds"][0]["first"] == sorted(dates)[-2]
    assert set(frozen["folds"][0]["stress"]) == {"CASH", "TECHNICAL", "CHRONOS_ONLY"}
    json.dumps(frozen, allow_nan=False)


def test_bad_calendar_insufficient_and_missing():
    obj, df, dates = setup()
    with pytest.raises(ValueError, match="Incomplete"):
        report(obj, df.drop(df.index[2]), dates, 1, 2, 2)
    with pytest.raises(ValueError, match="Calendar"):
        report(obj, df, set(sorted(dates)[1:]), 1, 2, 2)
    with pytest.raises(ValueError, match="Insufficient"):
        report(obj, df, dates, 5, 2, 2)


def test_reproducible_blocks():
    assert interval([1]*29) is None
    assert interval([2]*40) == [2,2]
    values = np.arange(-20,20)
    assert interval(values) == interval(values)
    a,b = interval(values)
    assert a < 0 < b


def test_forward_cost_stress_and_failure():
    obj, df, dates = setup()
    obj.settings.INITIAL_CAPITAL = 100000
    obj.chronos.forecast = obj.timesfm.forecast = lambda ctx: None
    original = obj.fees
    result = report(obj, df, dates, 1, 2, 2)
    for fold in result["folds"]:
        assert fold["base"]["CHRONOS_ONLY"]["status"] == "INVALID_OR_HALTED"
    assert obj.fees is original


def test_horizon_uses_future_close_only_when_available():
    from app.backtesting.research import forecast_quality
    import pandas as pd
    prices = pd.Series([99., 101., 109.], index=pd.date_range(
        "2024-01-15 10:00", periods=3, freq="5min", tz="Asia/Kolkata"))
    entry = dict(cutoff=prices.index[0].isoformat(), horizon=2, last=100.,
                 q10=98., q50=101., q90=104., model="x")
    assert not forecast_quality([entry], prices.iloc[:1], 5)
    assert forecast_quality([entry], prices, 5)["x"] == dict(
        n=1, mae=0., last_price_mae=1., interval_coverage=1., direction_accuracy=1.)

from unittest.mock import Mock

import numpy as np
import pandas as pd

from app.forecasting.contract import decode
from app.paper_service import slots
from app.paper_signals import FRAMES, MODES, Signals, accounts
from app.trading.journal import encode


def candle(n):
    return dict(open=n, high=n + 2, low=n - 1, close=n + 1, volume=1000)


def test_alignment_and_instrument_separation():
    s = Signals(["A", "B"])
    counts = {k: 0 for k in FRAMES}
    for i, stamp in enumerate(slots("2030-01-07")):
        for n in s.append(stamp, "A", candle(i + 100)):
            counts[n] += 1
            assert s.series["A", n][-1][1]["close"] == 101 + i
    assert counts == {5: 72, 15: 24, 30: 12, 60: 6}
    assert not s.series["B", 5]
    assert s.series["A", 60][0][1] == dict(open=100, high=113, low=99, close=112, volume=12000)
    assert len(set(accounts(True))) == 80 and len(set(accounts(False))) == 16


def test_holes_do_not_complete_bars():
    s = Signals(["A"])
    stamps = slots("2030-01-07")
    s.append(stamps[0], "A", candle(99))
    assert s.append(stamps[2], "A", candle(100)) == [5]
    assert s.append(slots("2030-01-08")[0], "A", candle(101)) == [5]
    assert s.evaluate("A", 5)["signals"] == {}


def test_cached_horizons_and_model_failure():
    s = Signals(["X"], True)
    for date in pd.bdate_range("2030-01-07", periods=86):
        for i, stamp in enumerate(slots(str(date.date()))):
            s.append(stamp, "X", candle(100 + i))

    def forecast(prices, h):
        assert len(prices) == 512
        return decode("test", prices[-1], h, np.tile([160, 180, 190], (h, 1)), np.full(h, 180))

    s.chronos.forecast = Mock(side_effect=forecast)
    s.timesfm.forecast = Mock(side_effect=forecast)
    for n in FRAMES:
        out = s.evaluate("X", n)
        assert set(out["signals"]) == set(MODES)
        assert out["signals"]["CHRONOS_ONLY"]["chronos_forecast"]["prediction_length"] == 60 // n
        assert encode(out)
    assert s.chronos.forecast.call_count == 4
    s.chronos.forecast = Mock(return_value=None)
    out = s.evaluate("X", 5)
    assert "chronos" in out["unavailable"]
    assert "CHRONOS_TIMESFM" not in out["signals"]

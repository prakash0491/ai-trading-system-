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


def test_independent_batch_endpoints_and_model_failure():
    s = Signals(["A", "B"], True)
    stamps = pd.date_range("2030-01-07 09:15", periods=512, freq="5min", tz="Asia/Kolkata")
    keys = list(s.series)
    for i, key in enumerate(keys):
        s.series[key].extend((stamp, candle(100 + i)) for stamp in stamps)

    def forecasts(inputs, length):
        assert length == 12 and len(inputs) == 8
        return [
            decode(
                "test",
                x[-1],
                length,
                np.array([[x[-1] + j - 1, x[-1] + j, x[-1] + j + 1] for j in range(1, 13)]),
                x[-1] + np.arange(1, 13),
            )
            for x in inputs
        ]

    s.chronos.forecast_batch = Mock(side_effect=forecasts)
    s.timesfm.forecast_batch = Mock(side_effect=forecasts)
    for i, row in enumerate(s.evaluate_batch(keys)):
        n = 60 // row["minutes"]
        assert row["forecasts"]["chronos"]["median"] == 101 + i + n
        assert row["signals"]["TIMESFM_ONLY"]["timesfm_forecast"]["prediction_length"] == n
        assert set(row["signals"]) == set(MODES)
    assert s.chronos.forecast_batch.call_count == s.timesfm.forecast_batch.call_count == 1
    s.chronos.forecast_batch = Mock(side_effect=TimeoutError())
    for row in s.evaluate_batch(keys):
        assert set(row["signals"]) == {"TECHNICAL", "TIMESFM_ONLY"}
        assert row["unavailable"] == ["chronos"]


def test_bad_timesfm_row_isolated():
    s = Signals(["A", "B"], True)
    data = np.array([[[103.0, 99.0, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0]]] * 2)
    data[0, 0, 1] = np.nan
    s.timesfm.model = Mock()
    s.timesfm.model.forecast.return_value = (data[:, :, 5], data)
    a, b = s.timesfm.forecast_batch([[101.0, 102.0], [100.0, 101.0]], 1)
    assert a is None and b["last_price"] == 101.0

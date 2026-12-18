from types import SimpleNamespace
import numpy as np
import pytest

from app.forecasting.contract import decode
from app.forecasting.timesfm_model import TimesFMForecaster
from app.strategy.signal_engine import SignalEngine


def output(median=101):
    return decode("model", 100, 12, np.tile([95, median, 105], (12, 1)), np.full(12, 100))


def test_timesfm_columns():
    model = TimesFMForecaster()
    channels = np.tile([100.5, 96, 97, 98, 99, 101, 102, 103, 104, 105], (1, 12, 1))
    model.model = SimpleNamespace(forecast=lambda **kwargs: (channels[:,:,5], channels))
    r = model.forecast(np.full(512, 100))
    assert r["median_final"] == 101 and r["direction"] == "UP"
    assert [r["quantiles"][k][-1] for k in ("q10","q50","q90")] == [96,101,105]
    assert r["mean"][-1] == 100.5


@pytest.mark.parametrize("q", [[2,1,3], [1,1,1], [1,np.nan,3], [1,2,np.inf], [-1,1,2]])
def test_malformed(q):
    with pytest.raises(ValueError):
        decode("test", 100, 1, [q], [1])


def test_veto_and_ablation():
    engine = SignalEngine()
    tech = {"close": 100, "rsi": 50, "ema_crossover": 1}
    up, down = output(103), output(97)
    for a,b in [(up, down), (down, up), (up, None), (None, up), (up, output(100)),
                (up, dict(up,last_price=99)), (up, dict(up,quantiles={}))]:
        assert engine.generate_signal(a,b,tech).signal == "NO_TRADE"
    assert engine.generate_signal(up,down,tech,mode="CHRONOS_ONLY").signal == "LONG"
    assert engine.generate_signal(down,up,tech,mode="TIMESFM_ONLY").signal == "LONG"
    tech["ema_crossover"] = -1
    assert engine.generate_signal(up,up,tech).signal == "LONG"
    assert engine.generate_signal(up,up,tech,mode="CHRONOS_TIMESFM_TECHNICAL").signal == "NO_TRADE"
    assert engine.generate_signal(up,up,tech,mode="CASH").signal == "NO_TRADE"


@pytest.mark.parametrize("index,label,score", [(0, "positive", 1), (1, "negative", -1), (2, "neutral", 0)])
def test_finbert(index, label, score):
    from app.sentiment.finbert import FinBERTAnalyzer
    obj = FinBERTAnalyzer()
    obj.labels = ["positive", "negative", "neutral"]
    result = obj._decode(np.eye(3)[index])
    assert result["sentiment"] == label
    assert result["probabilities"][label] == 1
    assert result["sentiment_score"] == score

"""Prove timestamp cutoffs, input causality and exchange-local session handling."""
import pandas as pd
import pytest

from app.backtesting.engine import BacktestEngine
from app.backtesting.data_loader import HistoricalDataLoader
from app.config import Settings
from run_baseline_backtest_v2 import create_synthetic_data


def engine():
    obj = BacktestEngine(Settings(INITIAL_CAPITAL=100000, CHRONOS_CONTEXT_LENGTH=50, TIMESFM_CONTEXT_LENGTH=50))
    obj.set_strategy_mode("CHRONOS_ONLY")
    obj.contexts = []
    obj.chronos.forecast = lambda ctx: obj.contexts.append(ctx.tolist())
    return obj


def test_only_closed_history_and_prefix_invariance():
    df = create_synthetic_data(65)
    limit = df.index[55] + pd.Timedelta(minutes=2)
    a, b = engine(), engine()
    result = a.run(df, as_of=limit)
    assert result.equity_curve[-1]["timestamp"] == df.index[55].isoformat()
    assert a.contexts[0] == df.close.iloc[:50].tolist()
    assert a.contexts[-1] == df.close.iloc[4:54].tolist()
    df.iloc[55:, :4] *= 2
    changed = b.run(df, as_of=limit)
    assert a.contexts == b.contexts
    assert result.decisions == changed.decisions


def test_utc_and_local_are_identical(tmp_path):
    frame = create_synthetic_data(72)
    loader = HistoricalDataLoader()
    for version in (frame.tz_localize(None), frame.tz_convert("UTC")):
        version.to_csv(tmp_path/"input.csv", index_label="timestamp")
        parsed = loader.load_csv(tmp_path/"input.csv")
        assert parsed.index[0] == frame.index[0]
        assert engine().run(parsed).equity_curve == engine().run(frame).equity_curve


def test_missing_duplicate_offgrid_and_overnight():
    df = create_synthetic_data(144)
    assert len(engine().run(df).equity_curve) == 144
    with pytest.raises(ValueError):
        engine().run(df, sessions={"2024-01-15"})
    for bad in [df.drop(df.index[2]), pd.concat([df.iloc[:3], df]),
                df.tz_localize(None), df.shift(freq="1min")]:
        with pytest.raises(ValueError):
            engine().run(bad)


def test_no_inference_after_last_entry_or_before_warmup():
    obj = engine()
    df = create_synthetic_data(72)
    obj.run(df)
    assert len(obj.contexts) == 8  # 13:25 through 14:00 incl.
    obj.settings.CHRONOS_CONTEXT_LENGTH = 512
    obj.contexts.clear()
    obj.run(df)
    assert not obj.contexts

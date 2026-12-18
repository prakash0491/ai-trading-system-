"""Deterministic integration checks of each replay interface."""
import json
import pandas as pd
import pytest
from app.backtesting.engine import BacktestEngine
from app.backtesting import UnifiedBacktestEngine, MultiExperimentBacktestEngine
from app.backtesting.metrics import calculate_metrics
from app.config import Settings
from app.economics import Fees, money


def prices(n=70):
    index = pd.date_range("2024-01-15 09:15", periods=n, freq="5min", tz="Asia/Kolkata")
    return pd.DataFrame(dict(open=100., high=100.5, low=99.5, close=100., volume=20000), index=index)


def fixture(engine=BacktestEngine, **kw):
    s = Settings(INITIAL_CAPITAL=100000, MAX_RISK_PER_TRADE=200, DAILY_LOSS_LIMIT=400,
                 CHRONOS_CONTEXT_LENGTH=50, TIMESFM_CONTEXT_LENGTH=50, **kw)
    obj = engine(s)
    def up(ctx):
        return dict(direction="UP", last_price=100., confidence_score=.95, median_final=103.,
                    prediction_length=12, price_change_pct=3.,
                    quantiles={"q10": [101.]*12, "q50": [103.]*12, "q90": [105.]*12})
    obj.chronos.forecast = obj.timesfm.forecast = up
    return obj


def test_terminal_and_serialization(tmp_path):
    df = prices(53)
    obj = fixture()
    result = obj.run(df)
    t, = result.trades
    assert t.exit_reason == "END_OF_DATA"
    assert t.entry_timestamp == df.index[50].isoformat()
    assert result.metrics.net_pnl == t.pnl < 0
    assert result.metrics.gross_pnl == t.gross_pnl
    assert result.metrics.total_costs == t.transaction_costs
    assert result.metrics.final_capital == result.equity_curve[-1]["equity"]
    result.to_json(tmp_path/"replay.json")
    assert json.loads((tmp_path/"replay.json").read_text())["trades"][0]["pnl"] == t.pnl
    assert obj.run(df).trades == result.trades
    t.pnl, t.transaction_costs = 8, 2
    result.config.initial_capital = 1000
    assert calculate_metrics([t], result.config, []).final_capital == 1008
    assert calculate_metrics([], result.config, []).final_capital == 1000


def test_shared_forecasts_and_independent_books():
    frame = prices(55)
    engine = fixture(UnifiedBacktestEngine)
    calls = []
    predict = engine.chronos.forecast
    engine.chronos.forecast = lambda ctx: calls.append(len(ctx)) or predict(ctx)
    results = engine.run(frame)
    assert len(calls) == 1
    single = fixture().run(frame)
    other = fixture(MultiExperimentBacktestEngine).run(frame)
    assert single.trades == other["chronos_timesfm"].trades
    for result in results.values():
        assert result.metrics.executed_signals == 1
        reference = fixture()
        reference.set_strategy_mode(result.config.strategy_mode)
        assert result.trades == reference.run(frame).trades
        assert result.metrics.net_pnl == single.metrics.net_pnl
        assert result.trades is not single.trades


@pytest.mark.parametrize("setting,value", [
    ("DAILY_LOSS_LIMIT", 0), ("INITIAL_CAPITAL", 50), ("MAX_TRADES_PER_DAY", 0)])
def test_risk_rejection(setting, value):
    engine = fixture()
    setattr(engine.settings, setting, value)
    result = engine.run(prices())
    assert not result.trades and result.metrics.rejected_signals > 0


def test_no_signal_and_no_lookahead():
    engine = fixture()
    df = prices()
    engine.chronos.forecast = engine.timesfm.forecast = lambda ctx: None
    assert not engine.run(df).trades
    baseline = fixture().run(df)
    df.iloc[55:, df.columns.get_loc("high")] = 120
    changed = fixture().run(df)
    assert baseline.trades and changed.trades
    assert changed.equity_curve[:55] == baseline.equity_curve[:55]
    assert changed.trades[0].exit_reason == "TARGET_HIT"
    assert baseline.trades[0].exit_reason == "TIMEOUT"


def test_cost_stress():
    obj = fixture()
    obj.fees = Fees.zero()
    assert obj.run(prices()).metrics.net_pnl == 0
    obj.configure_costs(slippage_percent=.1)
    assert obj.run(prices()).metrics.net_pnl < 0


def test_journal_prefix_replay_and_tamper(tmp_path):
    path = tmp_path/"simulation.db"
    frame = prices()
    pending = fixture().resume(frame.iloc[:50], path)
    assert pending.pending and not pending.unresolved
    opened = fixture().resume(frame.iloc[:52], path)
    assert opened.unresolved and opened.exposure["quantity"] > 0
    with pytest.raises(ValueError, match="history"):
        fixture().resume(frame.iloc[:51], path)
    tampered = frame.copy()
    tampered.iloc[0, 0] = 99.9
    with pytest.raises(ValueError, match="history"):
        fixture().resume(tampered, path)
    resumed = fixture().resume(frame, path)
    replay = fixture().run(frame)
    assert resumed.trades == replay.trades and resumed.equity_curve == replay.equity_curve
    assert resumed.trades == fixture().resume(frame, path).trades
    assert not resumed.unresolved


def test_cli_paper_only(tmp_path):
    from run import main
    csv = tmp_path/"bars.csv"
    prices().to_csv(csv, index_label="timestamp")
    args = [str(csv), "--output", str(tmp_path/"result.json"), "--journal", str(tmp_path/"trial.db")]
    result = main(args)
    assert not result.trades and result.metrics.final_capital == 1000
    with pytest.raises(SystemExit):
        main(args)

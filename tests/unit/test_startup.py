import pytest
from pydantic import ValidationError
from app.config import Settings
from app.backtesting.engine import BacktestEngine
from app.backtesting import MultiExperimentBacktestEngine, UnifiedBacktestEngine
from app.data.candles import create_candle_fetcher
from app.risk.risk_engine import create_risk_engine
from app.trading.paper_trader import create_paper_trader


@pytest.mark.parametrize("flag", ["false", "no", "off", "0"])
def test_refuse_live(monkeypatch, flag):
    monkeypatch.setenv("PAPER_TRADING", flag)
    with pytest.raises(ValidationError):
        Settings()


def test_dependencies(tmp_path):
    import run
    broker = object()
    assert create_candle_fetcher(broker).broker is broker
    config = Settings(TRADES_CSV=tmp_path/"paper.csv")
    risk = create_risk_engine(config)
    trader = create_paper_trader(risk)
    assert trader.risk_engine is risk
    assert trader.settings is config
    for engine in (BacktestEngine, UnifiedBacktestEngine, MultiExperimentBacktestEngine):
        assert engine(config).settings is config
    with pytest.raises(ValidationError):
        config.PAPER_TRADING = False


def test_baselines(monkeypatch, tmp_path):
    import run_baseline_backtest as first
    import run_baseline_backtest_v2 as second
    monkeypatch.chdir(tmp_path)
    engine = UnifiedBacktestEngine()
    for model in (engine.chronos, engine.timesfm):
        monkeypatch.setattr(model, "forecast", lambda *args: None)
    frame = first.create_synthetic_data(300)
    for module in (first, second):
        results = module.run_experiments(frame, engine)
        assert set(results) == set(engine.EXPERIMENT_CONFIG)
        assert all(not result.trades for result in results.values())


@pytest.mark.parametrize("option", [
    {"MAX_OPEN_POSITIONS":2}, {"MAX_TRADES_PER_DAY":3}, {"FORCE_EXIT_TIME":"26:00"},
    {"FINBERT_ENABLED":True}, {"ENVIRONMENT":"production"}, {"INITIAL_CAPITAL":float("nan")},
    {"MAX_RISK_PER_TRADE":-1}, {"CHRONOS_CONTEXT_LENGTH":0}])
def test_reject_unsupported_configuration(option):
    with pytest.raises(ValueError):
        Settings(**option)

"""Named strategy results, sharing the same input forecasts."""
from app.backtesting.engine import BacktestEngine


class UnifiedBacktestEngine(BacktestEngine):
    EXPERIMENT_CONFIG = dict(zip((
        "Chronos-2 Only", "TimesFM 2.5 Only", "Chronos-2 + TimesFM Agreement",
        "Chronos-2 + TimesFM + Technical"), BacktestEngine.STRATEGY_MODES, strict=True))

    def run(self, df, **options):
        return self.run_modes(df, self.EXPERIMENT_CONFIG, **options)


def create_unified_backtest_engine(settings=None):
    return UnifiedBacktestEngine(settings)

"""Legacy experiment names backed by the same simulation engine."""
from app.backtesting.engine import BacktestEngine


class MultiExperimentBacktestEngine(BacktestEngine):
    def run(self, df, **options):
        return self.run_modes(df, {m.lower(): m for m in self.STRATEGY_MODES}, **options)


def create_multi_experiment_backtest_engine(settings=None):
    return MultiExperimentBacktestEngine(settings)

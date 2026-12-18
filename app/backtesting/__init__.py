"""Backtest factories. Avoid importing engines from the ledger module."""
__all__ = ["UnifiedBacktestEngine", "create_unified_backtest_engine",
           "MultiExperimentBacktestEngine", "create_multi_experiment_backtest_engine"]


def __getattr__(name):
    from importlib import import_module
    if name not in __all__:
        raise AttributeError(name)
    module = "unified_engine" if "unified" in name.lower() else "multi_experiment_engine"
    return getattr(import_module(f"{__name__}.{module}"), name)

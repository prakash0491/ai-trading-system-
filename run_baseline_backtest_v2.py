#!/usr/bin/env python
"""Run unified baseline historical backtest experiments with shared inference"""
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import pytz

from app.backtesting.unified_engine import UnifiedBacktestEngine, create_unified_backtest_engine
from app.config import Settings
from app.utils.time_utils import IST


def create_synthetic_data(n=720, trend=0.0, volatility=0.5, seed=42):
    """Create synthetic OHLCV data for testing"""
    np.random.seed(seed)
    base_time = IST.localize(datetime(2024, 1, 15, 9, 15, 0))
    sessions = pd.bdate_range(base_time.date(), periods=(n+71)//72, tz=IST)
    dates = pd.DatetimeIndex([day + pd.Timedelta(minutes=555+5*i)
                              for day in sessions for i in range(72)][:n])
    
    prices = []
    base_price = 50.0  # Lower price to fit in capital
    for i in range(n):
        price = base_price + i * trend + np.random.randn() * volatility
        prices.append(max(price, 1.0))
    
    df = pd.DataFrame({
        "open": [p + 0.05 for p in prices],
        "high": [p + 0.3 for p in prices],
        "low": [p - 0.2 for p in prices],
        "close": prices,
        "volume": [10000] * n,
    }, index=dates)
    
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    
    return df


def run_experiments(df, engine=None, costs=None):
    engine = engine or UnifiedBacktestEngine()
    if costs is not None:
        engine.configure_costs(**costs)
    return engine.run(df)


def main():
    print("PAPER ONLY | Synthetic fixture | Not a profitability evaluation")
    results = run_experiments(create_synthetic_data())
    for name, result in results.items():
        print(name, result.metrics.total_trades, result.metrics.net_pnl)
    return results


if __name__ == "__main__":
    main()

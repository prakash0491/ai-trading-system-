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


def create_synthetic_data(n=500, trend=0.0, volatility=0.5, seed=42):
    """Create synthetic OHLCV data for testing"""
    np.random.seed(seed)
    base_time = IST.localize(datetime(2024, 1, 15, 9, 15, 0))
    dates = pd.date_range(start=base_time, periods=n, freq="5min", tz="Asia/Kolkata")
    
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


def run_experiment(engine, name, mode, df, costs=None):
    """Run a single backtest experiment"""
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {name}")
    print(f"Mode: {mode}")
    print(f"{'='*60}")
    
    settings = Settings()
    engine = UnifiedBacktestEngine()
    engine.settings = settings
    
    if costs:
        engine.configure_costs(
            brokerage=costs.get("brokerage", 0.0),
            stt=costs.get("stt", 0.0),
            exchange_charges=costs.get("exchange_charges", 0.0),
            gst=costs.get("gst", 0.0),
            stamp_duty=costs.get("stamp_duty", 0.0),
            slippage_percent=costs.get("slippage", 0.0)
        )
    
    result = engine.run(df)
    
    metrics = result.metrics
    print("Total Trades:", metrics.total_trades)
    print("Winning Trades:", metrics.winning_trades)
    print("Losing Trades:", metrics.losing_trades)
    print("Win Rate: {:.2%}".format(metrics.win_rate))
    print("Gross P&L: Rs.{:.2f}".format(metrics.gross_pnl))
    print("Total Costs: Rs.{:.2f}".format(metrics.total_costs))
    print("Net P&L: Rs.{:.2f}".format(metrics.net_pnl))
    print("Profit Factor: {:.2f}".format(metrics.profit_factor))
    print("Max Drawdown: Rs.{:.2f} ({:.2f}%)".format(metrics.max_drawdown, metrics.max_drawdown_pct))
    print("Avg Win: Rs.{:.2f}".format(metrics.avg_win))
    print("Avg Loss: Rs.{:.2f}".format(metrics.avg_loss))
    print("Avg Holding Time: {:.1f} min".format(metrics.avg_holding_minutes))
    print("Long Trades:", metrics.long_trades)
    print("Short Trades:", metrics.short_trades)
    print("Rejected Signals:", metrics.rejected_signals)
    
    return {
        "name": name,
        "mode": mode,
        "costs": costs,
        "total_trades": metrics.total_trades,
        "winning_trades": metrics.winning_trades,
        "losing_trades": metrics.losing_trades,
        "win_rate": metrics.win_rate,
        "gross_pnl": metrics.gross_pnl,
        "total_costs": metrics.total_costs,
        "net_pnl": metrics.net_pnl,
        "profit_factor": metrics.profit_factor,
        "max_drawdown": metrics.max_drawdown,
        "max_drawdown_pct": metrics.max_drawdown_pct,
        "avg_win": metrics.avg_win,
        "avg_loss": metrics.avg_loss,
        "avg_holding_minutes": metrics.avg_holding_minutes,
        "long_trades": metrics.long_trades,
        "short_trades": metrics.short_trades,
        "rejected_signals": metrics.rejected_signals,
        "equity_curve": result.equity_curve,
        "trades": [
            {
                "entry_timestamp": t.entry_timestamp,
                "exit_timestamp": t.exit_timestamp,
                "side": t.side,
                "quantity": t.quantity,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "stop_loss": t.stop_loss,
                "target_price": t.target_price,
                "exit_reason": t.exit_reason,
                "pnl": t.pnl,
                "pnl_percentage": t.pnl_percentage,
                "holding_minutes": t.holding_minutes,
                "forecast_agreement": t.forecast_agreement,
                "system_confidence_score": t.system_confidence_score,
                "transaction_costs": t.transaction_costs,
                "slippage": t.slippage
            }
            for t in result.trades
        ]
    }


def main():
    print("=" * 60)
    print("UNIFIED BASELINE HISTORICAL BACKTEST EXPERIMENTS")
    print("Shared Inference | Synthetic Data | 5-min candles | RELIANCE")
    print("=" * 60)
    
    # Create synthetic data
    print("Generating synthetic historical data...")
    df = create_synthetic_data(n=500, trend=0.01, volatility=0.5, seed=42)
    print(f"Generated {len(df)} candles from {df.index[0]} to {df.index[-1]}")
    print(f"Price range: {df['close'].min():.2f} - {df['close'].max():.2f}")
    
    # Define experiments
    experiments = [
        ("Chronos-2 Only", "CHRONOS_ONLY"),
        ("TimesFM 2.5 Only", "TIMESFM_ONLY"),
        ("Chronos-2 + TimesFM Agreement", "CHRONOS_TIMESFM"),
        ("Chronos-2 + TimesFM + Technical", "CHRONOS_TIMESFM_TECHNICAL"),
    ]
    
    # Transaction costs (Indian equity)
    costs = {
        "brokerage": 0.03,      # 0.03%
        "stt": 0.025,           # 0.025% (STT on sell side)
        "exchange_charges": 0.00345,  # 0.00345%
        "gst": 18.0,            # 18% on brokerage + exchange
        "stamp_duty": 0.015,    # 0.015% on buy side
        "slippage": 0.05        # 0.05%
    }
    
    all_results = {}
    
    # Run experiments with zero costs first
    print("\n" + "="*60)
    print("PHASE 1: ZERO TRANSACTION COSTS")
    print("="*60)
    
    for name, mode in experiments:
        all_results[f"{name}_zero_costs"] = run_experiment(name, mode, df, costs=None)
    
    # Run experiments with transaction costs
    print("\n" + "="*60)
    print("PHASE 2: WITH TRANSACTION COSTS & SLIPPAGE")
    print("="*60)
    print(f"Brokerage: {costs['brokerage']}% | STT: {costs['stt']}% | Exchange: {costs['exchange_charges']}%")
    print(f"GST: {costs['gst']}% | Stamp Duty: {costs['stamp_duty']}% | Slippage: {costs['slippage']}%")
    
    for name, mode in experiments:
        all_results[f"{name}_with_costs"] = run_experiment(name, mode, df, costs=costs)
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"backtest_results_{timestamp}.json"
    
    output = {
        "timestamp": timestamp,
        "data_config": {
            "symbol": "RELIANCE",
            "timeframe": "5-minute",
            "candles": len(df),
            "period_start": str(df.index[0]),
            "period_end": str(df.index[-1]),
            "synthetic": True,
            "base_price": 50.0,
            "trend": 0.01,
            "volatility": 0.5,
            "seed": 42
        },
        "strategy_config": {
            "chronos_model": "amazon/chronos-2",
            "timesfm_model": "google/timesfm-2.5-200m-pytorch",
            "chronos_context_length": 512,
            "timesfm_context_length": 512,
            "prediction_length": 12,
            "max_risk_per_trade": 20.0,
            "daily_loss_limit": 60.0,
            "max_trades_per_day": 8,
            "max_open_positions": 1,
            "force_exit_time": "15:15",
            "initial_capital": 1000.0
        },
        "costs_config": costs,
        "results": all_results
    }
    
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    
    print(f"\n{'='*60}")
    print(f"Results saved to: {output_file}")
    print("="*60)
    
    # Summary table
    print("\nSUMMARY TABLE (Net P&L):")
    print(f"{'Experiment':<40} {'Zero Costs':>15} {'With Costs':>15}")
    print("-" * 70)
    for name, mode in experiments:
        zero = all_results[f"{name}_zero_costs"]["net_pnl"]
        with_c = all_results[f"{name}_with_costs"]["net_pnl"]
        print(f"{name:<40} {zero:>15.2f} {with_c:>15.2f}")


if __name__ == "__main__":
    main()
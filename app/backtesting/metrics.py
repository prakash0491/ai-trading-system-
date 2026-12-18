"""Backtest metrics calculation"""
from typing import List, Optional
import numpy as np
from app.economics import money

from app.backtesting.result import BacktestTrade, BacktestMetrics, BacktestConfig


def calculate_metrics(
    trades: List[BacktestTrade],
    config: BacktestConfig,
    equity_curve: List[dict]
) -> BacktestMetrics:
    """Calculate all backtest metrics from trade list"""
    
    metrics = BacktestMetrics()
    metrics.initial_capital = config.initial_capital
    metrics.final_capital = config.initial_capital
    
    # Basic trade counts
    metrics.total_trades = len(trades)
    pnl_values = [t.pnl for t in trades]
    
    winning = [p for p in pnl_values if p > 0]
    losing = [p for p in pnl_values if p < 0]
    
    metrics.winning_trades = len(winning)
    metrics.losing_trades = len(losing)
    metrics.win_rate = metrics.winning_trades / metrics.total_trades if metrics.total_trades > 0 else 0.0
    
    # P&L
    metrics.net_pnl = money(sum(pnl_values))
    metrics.total_costs = money(sum(t.transaction_costs for t in trades))
    metrics.gross_pnl = money(metrics.net_pnl + metrics.total_costs)
    metrics.final_capital = money(config.initial_capital + metrics.net_pnl)
    metrics.max_capital = metrics.min_capital = config.initial_capital
    
    # Average win/loss
    metrics.avg_win = np.mean(winning) if winning else 0.0
    metrics.avg_loss = np.mean(losing) if losing else 0.0
    
    # Profit factor
    gross_profit = sum(winning) if winning else 0.0
    gross_loss = abs(sum(losing)) if losing else 0.0
    metrics.profit_factor = gross_profit / gross_loss if gross_loss > 0 else (float('inf') if winning else 0.0)
    
    # Max drawdown
    if equity_curve:
        equity_values = [e.get("equity", config.initial_capital) for e in equity_curve]
        metrics.max_drawdown, metrics.max_drawdown_pct = _calculate_max_drawdown(equity_values, config.initial_capital)
    
    # Largest win/loss
    metrics.largest_win = max(pnl_values) if pnl_values else 0.0
    metrics.largest_loss = min(pnl_values) if pnl_values else 0.0
    
    # Holding time
    holding_times = [t.holding_minutes for t in trades]
    metrics.avg_holding_minutes = np.mean(holding_times) if holding_times else 0.0
    
    # Long/short breakdown
    metrics.long_trades = sum(1 for t in trades if t.side == "LONG")
    metrics.short_trades = sum(1 for t in trades if t.side == "SHORT")
    
    # Capital tracking
    if equity_curve:
        equity_values = [e.get("equity", config.initial_capital) for e in equity_curve]
        metrics.max_capital = max([config.initial_capital, *equity_values])
        metrics.min_capital = min([config.initial_capital, *equity_values])
    
    return metrics


def _calculate_max_drawdown(equity_values: List[float], initial_capital: float) -> tuple:
    """Calculate maximum drawdown in absolute and percentage terms"""
    if not equity_values:
        return 0.0, 0.0
    
    peak = initial_capital
    max_dd = 0.0
    max_dd_pct = 0.0
    
    for equity in equity_values:
        if equity > peak:
            peak = equity
        dd = peak - equity
        dd_pct = (dd / peak) * 100 if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct
    
    return max_dd, max_dd_pct


def calculate_rejected_signals(rejected_count: int, metrics: BacktestMetrics) -> BacktestMetrics:
    """Add rejected signal count to metrics"""
    metrics.rejected_signals = rejected_count
    return metrics
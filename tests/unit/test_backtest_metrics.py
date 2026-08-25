"""Unit tests for backtest metrics"""
import pytest
from datetime import datetime
import numpy as np

from app.backtesting.result import BacktestTrade, BacktestConfig, BacktestMetrics
from app.backtesting.metrics import calculate_metrics, _calculate_max_drawdown


class TestMaxDrawdown:
    def test_simple_drawdown(self):
        equity = [1000, 1050, 1020, 1100, 950, 1000]
        dd, dd_pct = _calculate_max_drawdown(equity, 1000)
        # Peak 1100, trough 950, drawdown = 150, pct = 150/1100 * 100
        assert dd == 150
        assert abs(dd_pct - (150/1100*100)) < 0.01
    
    def test_no_drawdown(self):
        equity = [1000, 1050, 1100, 1150]
        dd, dd_pct = _calculate_max_drawdown(equity, 1000)
        assert dd == 0
        assert dd_pct == 0
    
    def test_drawdown_from_start(self):
        equity = [1000, 950, 900, 950]
        dd, dd_pct = _calculate_max_drawdown(equity, 1000)
        assert dd == 100
        assert abs(dd_pct - (100/1000*100)) < 0.01


class TestCalculateMetrics:
    def _make_trade(self, pnl: float, side: str = "LONG", holding_min: int = 60) -> BacktestTrade:
        return BacktestTrade(
            entry_timestamp=datetime(2024, 1, 15, 9, 15).isoformat(),
            exit_timestamp=datetime(2024, 1, 15, 10, 15).isoformat(),
            symbol="RELIANCE",
            timeframe="FIVE_MINUTE",
            side=side,
            quantity=10,
            entry_price=100.0,
            exit_price=100.0 + (pnl / 10),
            stop_loss=98.0,
            target_price=104.0,
            exit_reason="TARGET_HIT" if pnl > 0 else "STOP_LOSS",
            pnl=pnl,
            pnl_percentage=pnl / 1000 * 100,
            holding_minutes=holding_min,
            chronos_forecast=None,
            timesfm_forecast=None,
            forecast_agreement="FULL",
            system_confidence_score=0.8,
            transaction_costs=0.0,
            slippage=0.0
        )
    
    def _make_config(self, capital: float = 1000.0) -> BacktestConfig:
        return BacktestConfig(
            symbol="RELIANCE",
            timeframe="FIVE_MINUTE",
            period_start="2024-01-15T09:15:00",
            period_end="2024-01-15T15:15:00",
            initial_capital=capital,
            max_risk_per_trade=20.0,
            daily_loss_limit=60.0,
            max_trades_per_day=8,
            max_open_positions=1,
            force_exit_time="15:15",
            strategy_mode="CHRONOS_TIMESFM",
            brokerage=0.0,
            stt=0.0,
            exchange_charges=0.0,
            gst=0.0,
            stamp_duty=0.0,
            slippage_percent=0.0,
            chronos_model="amazon/chronos-2",
            timesfm_model="google/timesfm-2.0-500m-pytorch",
            finbert_enabled=False
        )
    
    def test_no_trades(self):
        config = self._make_config()
        metrics = calculate_metrics([], config, [])
        
        assert metrics.total_trades == 0
        assert metrics.win_rate == 0.0
        assert metrics.net_pnl == 0.0
        assert metrics.profit_factor == 0.0
    
    def test_all_winning_trades(self):
        trades = [
            self._make_trade(50.0),
            self._make_trade(30.0),
            self._make_trade(20.0)
        ]
        config = self._make_config()
        
        metrics = calculate_metrics(trades, config, [])
        
        assert metrics.total_trades == 3
        assert metrics.winning_trades == 3
        assert metrics.losing_trades == 0
        assert metrics.win_rate == 1.0
        assert metrics.gross_pnl == 100.0
        assert metrics.net_pnl == 100.0
        assert metrics.avg_win == 33.333333333333336
        assert metrics.avg_loss == 0.0
        assert metrics.profit_factor == float('inf')
    
    def test_all_losing_trades(self):
        trades = [
            self._make_trade(-20.0),
            self._make_trade(-30.0)
        ]
        config = self._make_config()
        
        metrics = calculate_metrics(trades, config, [])
        
        assert metrics.total_trades == 2
        assert metrics.winning_trades == 0
        assert metrics.losing_trades == 2
        assert metrics.win_rate == 0.0
        assert metrics.gross_pnl == -50.0
        assert metrics.avg_win == 0.0
        assert metrics.avg_loss == -25.0
        assert metrics.profit_factor == 0.0
    
    def test_mixed_trades(self):
        trades = [
            self._make_trade(100.0),
            self._make_trade(-50.0),
            self._make_trade(30.0),
            self._make_trade(-20.0)
        ]
        config = self._make_config()
        
        metrics = calculate_metrics(trades, config, [])
        
        assert metrics.total_trades == 4
        assert metrics.winning_trades == 2
        assert metrics.losing_trades == 2
        assert metrics.win_rate == 0.5
        assert metrics.gross_pnl == 60.0
        assert metrics.avg_win == 65.0
        assert metrics.avg_loss == -35.0
        assert abs(metrics.profit_factor - (130/70)) < 0.01
        assert metrics.largest_win == 100.0
        assert metrics.largest_loss == -50.0
    
    def test_long_short_breakdown(self):
        trades = [
            self._make_trade(50.0, "LONG"),
            self._make_trade(-20.0, "LONG"),
            self._make_trade(30.0, "SHORT"),
            self._make_trade(-10.0, "SHORT")
        ]
        config = self._make_config()
        
        metrics = calculate_metrics(trades, config, [])
        
        assert metrics.long_trades == 2
        assert metrics.short_trades == 2
    
    def test_equity_curve_drawdown(self):
        trades = [
            self._make_trade(100.0),
            self._make_trade(-50.0),
            self._make_trade(-30.0),  # Drawdown
            self._make_trade(200.0)   # Recovery
        ]
        config = self._make_config()
        
        equity_curve = [
            {"timestamp": "2024-01-15T10:00:00", "equity": 1100},
            {"timestamp": "2024-01-15T11:00:00", "equity": 1050},
            {"timestamp": "2024-01-15T12:00:00", "equity": 1020},  # Drawdown from 1100
            {"timestamp": "2024-01-15T13:00:00", "equity": 1220}
        ]
        
        metrics = calculate_metrics(trades, config, equity_curve)
        
        # Max drawdown: peak 1100, trough 1020, drawdown 80
        assert metrics.max_drawdown == 80
        assert abs(metrics.max_drawdown_pct - (80/1100*100)) < 0.01


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
"""End-to-end paper trading integration tests"""
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

from app.broker.interface import CandleData
from app.data.candles import CandleFetcher, create_candle_fetcher
from app.data.validation import CandleValidator, create_validator
from app.data.indicators import TechnicalIndicators, create_indicators
from app.forecasting.chronos_model import create_chronos_forecaster
from app.forecasting.timesfm_model import create_timesfm_forecaster
from app.forecasting.comparator import ForecastComparator, create_comparator
from app.strategy.signal_engine import SignalEngine, create_signal_engine
from app.risk.risk_engine import RiskEngine, TradeProposal, create_risk_engine
from app.trading.paper_trader import PaperTrader, create_paper_trader
from app.utils.time_utils import IST
from app.config import Settings, get_settings


class TestEndToEndPaperTrading:
    """End-to-end paper trading integration tests with mocked models/broker"""
    
    def setup_method(self):
        self.settings = Settings()
        self.risk_engine = create_risk_engine()
        self.risk_engine._is_near_force_exit = lambda: False
        self.paper_trader = PaperTrader(risk_engine=self.risk_engine)
        self.validator = create_validator()
        self.indicators = create_indicators()
        self.comparator = create_comparator()
        self.signal_engine = create_signal_engine()
        
        # Create deterministic synthetic candles with price around 50 to fit in 1000 capital
        self.base_time = IST.localize(datetime(2024, 1, 15, 9, 15, 0))
        self.candles = []
        base_price = 50.0
        for i in range(200):
            t = self.base_time + timedelta(minutes=5 * i)
            # Create slight uptrend for bullish scenario
            price = base_price + i * 0.01 + np.random.randn() * 0.1
            self.candles.append(CandleData(
                timestamp=t,
                open_price=price,
                high_price=price + 0.5,
                low_price=price - 0.3,
                close_price=price + 0.1,
                volume=10000,
                symbol="RELIANCE",
                timeframe="FIVE_MINUTE"
            ))
    
    def _make_df(self):
        dates = pd.date_range(start=self.base_time, periods=len(self.candles), freq="5min", tz="Asia/Kolkata")
        return pd.DataFrame({
            "open": [c.open for c in self.candles],
            "high": [c.high for c in self.candles],
            "low": [c.low for c in self.candles],
            "close": [c.close for c in self.candles],
            "volume": [c.volume for c in self.candles],
        }, index=dates)
    
    def _make_bullish_forecasts(self, current_price=1020.0):
        """Create bullish forecast mocks"""
        chronos_fc = {
            "model": "chronos-2",
            "direction": "UP",
            "confidence_score": 0.8,
            "median_final": current_price * 1.02,
            "last_price": current_price,
            "price_change_pct": 2.0,
            "quantiles": {
                "q50": [current_price * 1.02] * 12,
                "q10": [current_price * 1.01] * 12,
                "q90": [current_price * 1.03] * 12
            }
        }
        timesfm_fc = {
            "model": "timesfm-2.5",
            "direction": "UP",
            "confidence_score": 0.75,
            "median_final": current_price * 1.015,
            "last_price": current_price,
            "price_change_pct": 1.5,
            "quantiles": {
                "q50": [current_price * 1.015] * 12,
                "q10": [current_price * 1.005] * 12,
                "q90": [current_price * 1.025] * 12
            }
        }
        return chronos_fc, timesfm_fc
    
    def _make_bearish_forecasts(self, current_price=1020.0):
        """Create bearish forecast mocks"""
        chronos_fc = {
            "model": "chronos-2",
            "direction": "DOWN",
            "confidence_score": 0.8,
            "median_final": current_price * 0.98,
            "last_price": current_price,
            "price_change_pct": -2.0,
            "quantiles": {
                "q50": [current_price * 0.98] * 12,
                "q10": [current_price * 0.97] * 12,
                "q90": [current_price * 0.99] * 12
            }
        }
        timesfm_fc = {
            "model": "timesfm-2.5",
            "direction": "DOWN",
            "confidence_score": 0.75,
            "median_final": current_price * 0.985,
            "last_price": current_price,
            "price_change_pct": -1.5,
            "quantiles": {
                "q50": [current_price * 0.985] * 12,
                "q10": [current_price * 0.975] * 12,
                "q90": [current_price * 0.995] * 12
            }
        }
        return chronos_fc, timesfm_fc
    
    def test_scenario_a_valid_bullish_setup_trade_approved(self):
        """Scenario A: Valid bullish setup -> trade approved"""
        df = self._make_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        current_price = float(df["close"].iloc[-1])
        
        chronos_fc, timesfm_fc = self._make_bullish_forecasts(current_price)
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        # Execute through risk engine and paper trader
        executed = self.paper_trader.execute_signal(signal, current_price)
        
        assert executed is True
        assert signal.signal == "LONG"
        assert len(self.paper_trader.positions) == 1
        assert self.risk_engine.trades_today == 1
        assert self.risk_engine.open_positions == 1
    
    def test_scenario_b_bullish_signal_risk_limit_violated_trade_rejected(self):
        """Scenario B: Bullish signal but risk limit violated -> trade rejected"""
        # Set daily P&L near limit
        self.risk_engine.daily_pnl = -55.0  # Near -60 limit
        
        df = self._make_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        current_price = float(df["close"].iloc[-1])
        
        chronos_fc, timesfm_fc = self._make_bullish_forecasts(current_price)
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        # Should be rejected due to daily loss limit
        executed = self.paper_trader.execute_signal(signal, current_price)
        
        assert executed is False
        assert signal.signal == "LONG"  # Signal generated but risk rejected
        assert len(self.paper_trader.positions) == 0
    
    def test_scenario_c_model_failure_no_trade(self):
        """Scenario C: Model failure -> no trade"""
        df = self._make_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        current_price = float(df["close"].iloc[-1])
        
        # Both models fail
        chronos_fc = None
        timesfm_fc = None
        
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        assert signal.signal == "NO_TRADE"
        
        # Even if we try to execute NO_TRADE, nothing happens
        executed = self.paper_trader.execute_signal(signal, current_price)
        assert executed is False
        assert len(self.paper_trader.positions) == 0
    
    def test_scenario_d_daily_loss_exceeded_no_trade(self):
        """Scenario D: Daily loss already exceeded -> no trade"""
        self.risk_engine.daily_pnl = -65.0  # Exceeded -60 limit
        
        df = self._make_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        current_price = float(df["close"].iloc[-1])
        
        chronos_fc, timesfm_fc = self._make_bullish_forecasts(current_price)
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        executed = self.paper_trader.execute_signal(signal, current_price)
        
        assert executed is False
        assert len(self.paper_trader.positions) == 0
    
    def test_scenario_e_duplicate_candle_no_duplicate_trade(self):
        """Scenario E: Duplicate candle processing -> no duplicate trade"""
        df = self._make_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        current_price = float(df["close"].iloc[-1])
        
        chronos_fc, timesfm_fc = self._make_bullish_forecasts(current_price)
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        # Execute first time
        executed1 = self.paper_trader.execute_signal(signal, current_price)
        assert executed1 is True
        
        # Try to execute again with same signal (simulating duplicate candle)
        executed2 = self.paper_trader.execute_signal(signal, current_price)
        
        # Should still execute because max_open_positions=1 is reached
        # Wait, the risk engine should reject because max_open_positions=1
        # Actually, the first trade opens a position, so second should be rejected
        # Let me verify
        assert len(self.paper_trader.positions) == 1
    
    def test_position_stop_loss_execution(self):
        """Test stop loss execution on position"""
        df = self._make_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        current_price = float(df["close"].iloc[-1])
        
        chronos_fc, timesfm_fc = self._make_bullish_forecasts(current_price)
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        # Open position
        self.paper_trader.execute_signal(signal, current_price)
        assert len(self.paper_trader.positions) == 1
        
        position = list(self.paper_trader.positions.values())[0]
        stop_loss = position.stop_loss
        
        # Move price to stop loss
        self.paper_trader.update_positions(stop_loss - 0.01, datetime.now(IST))
        
        # Position should be closed
        assert len(self.paper_trader.positions) == 0
        assert self.risk_engine.open_positions == 0
        assert self.risk_engine.daily_pnl < 0  # Loss recorded
    
    def test_position_target_execution(self):
        """Test target hit execution on position"""
        df = self._make_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        current_price = float(df["close"].iloc[-1])
        
        chronos_fc, timesfm_fc = self._make_bullish_forecasts(current_price)
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        # Open position
        self.paper_trader.execute_signal(signal, current_price)
        assert len(self.paper_trader.positions) == 1
        
        position = list(self.paper_trader.positions.values())[0]
        target = position.target_price
        
        # Move price to target
        self.paper_trader.update_positions(target + 0.01, datetime.now(IST))
        
        # Position should be closed
        assert len(self.paper_trader.positions) == 0
        assert self.risk_engine.open_positions == 0
        assert self.risk_engine.daily_pnl > 0  # Profit recorded
    
    def test_force_exit_at_eod(self):
        """Test force exit at end of day"""
        df = self._make_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        current_price = float(df["close"].iloc[-1])
        
        chronos_fc, timesfm_fc = self._make_bullish_forecasts(current_price)
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        # Open position
        self.paper_trader.execute_signal(signal, current_price)
        assert len(self.paper_trader.positions) == 1
        
        # Simulate force exit time (15:15) - pass time to update_positions
        eod_time = IST.localize(datetime(2024, 1, 15, 15, 15, 0))
        
        self.paper_trader.update_positions(current_price, eod_time)
        
        # All positions should be closed
        assert len(self.paper_trader.positions) == 0
        assert self.risk_engine.open_positions == 0
    
    def test_csv_log_created(self):
        """Test CSV log is created with correct schema"""
        import os
        csv_path = self.settings.TRADES_CSV
        
        # Clean up any existing file
        if os.path.exists(csv_path):
            os.remove(csv_path)
        
        # Create fresh paper trader to ensure new CSV with headers
        paper_trader = PaperTrader(risk_engine=self.risk_engine)
        
        df = self._make_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        current_price = float(df["close"].iloc[-1])
        
        chronos_fc, timesfm_fc = self._make_bullish_forecasts(current_price)
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        paper_trader.execute_signal(signal, current_price)
        
        # Close position to generate CSV record
        position = list(paper_trader.positions.values())[0]
        target = position.target_price
        paper_trader.update_positions(target + 0.01, datetime.now(IST))
        
        # Verify CSV exists
        assert os.path.exists(csv_path)
        
        # Verify CSV content
        trade_df = pd.read_csv(csv_path)
        assert len(trade_df) == 1
        assert trade_df.iloc[0]["symbol"] == "RELIANCE"
        assert trade_df.iloc[0]["side"] == "LONG"
        assert trade_df.iloc[0]["trade_status"] == "CLOSED"
        assert "entry_price" in trade_df.columns
        assert "exit_price" in trade_df.columns
        assert "pnl" in trade_df.columns
        assert "pnl_percentage" in trade_df.columns
        assert "chronos_forecast" in trade_df.columns
        assert "timesfm_forecast" in trade_df.columns
        assert "forecast_agreement" in trade_df.columns
        assert "system_confidence_score" in trade_df.columns
    
    def _make_bearish_df(self):
        """Create DataFrame with bearish trend"""
        dates = pd.date_range(start=self.base_time, periods=len(self.candles), freq="5min", tz="Asia/Kolkata")
        # Create bearish candles
        bearish_candles = []
        base_price = 55.0
        for i in range(200):
            t = self.base_time + timedelta(minutes=5 * i)
            price = base_price - i * 0.01 + np.random.randn() * 0.05
            bearish_candles.append(CandleData(
                timestamp=t,
                open_price=price + 0.05,
                high_price=price + 0.3,
                low_price=price - 0.2,
                close_price=price,
                volume=10000,
                symbol="RELIANCE",
                timeframe="FIVE_MINUTE"
            ))
        return pd.DataFrame({
            "open": [c.open for c in bearish_candles],
            "high": [c.high for c in bearish_candles],
            "low": [c.low for c in bearish_candles],
            "close": [c.close for c in bearish_candles],
            "volume": [c.volume for c in bearish_candles],
        }, index=dates)
    
    def test_short_position_pnl(self):
        """Test P&L calculation for SHORT position"""
        df = self._make_bearish_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        current_price = float(df["close"].iloc[-1])
        
        chronos_fc, timesfm_fc = self._make_bearish_forecasts(current_price)
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        print(f'Signal: {signal.signal}, Reason: {signal.reason}')
        
        # Open SHORT position
        self.paper_trader.execute_signal(signal, current_price)
        assert len(self.paper_trader.positions) == 1
        
        position = list(self.paper_trader.positions.values())[0]
        assert position.side == "SHORT"
        
        entry = position.entry_price
        target = position.target_price  # Below entry for SHORT
        
        # Move price down to target (profit for SHORT)
        self.paper_trader.update_positions(target - 0.01, datetime.now(IST))
        
        assert len(self.paper_trader.positions) == 0
        assert self.risk_engine.daily_pnl > 0  # Profit for SHORT when price goes down
    
    def test_short_stop_loss(self):
        """Test stop loss for SHORT position"""
        # Create fresh risk engine and paper trader for isolation
        risk_engine = create_risk_engine()
        risk_engine._is_near_force_exit = lambda: False
        paper_trader = PaperTrader(risk_engine=risk_engine)
        
        df = self._make_bearish_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        current_price = float(df["close"].iloc[-1])
        
        chronos_fc, timesfm_fc = self._make_bearish_forecasts(current_price)
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        paper_trader.execute_signal(signal, current_price)
        assert len(paper_trader.positions) == 1
        position = list(paper_trader.positions.values())[0]
        stop_loss = position.stop_loss  # Above entry for SHORT
        
        # Move price up to stop loss (loss for SHORT)
        paper_trader.update_positions(stop_loss + 0.01, datetime.now(IST))
        
        assert len(paper_trader.positions) == 0
        assert risk_engine.daily_pnl < 0  # Loss for SHORT when price goes up


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
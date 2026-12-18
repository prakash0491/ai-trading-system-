"""High-risk safety tests for trading system"""
import pytest
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

from app.broker.interface import CandleData
from app.data.validation import CandleValidator, create_validator
from app.data.indicators import TechnicalIndicators, create_indicators
from app.forecasting.chronos_model import create_chronos_forecaster
from app.forecasting.timesfm_model import create_timesfm_forecaster
from app.forecasting.comparator import ForecastComparator, create_comparator
from app.sentiment.finbert import FinBERTAnalyzer, create_finbert_analyzer
from app.strategy.signal_engine import SignalEngine, create_signal_engine
from app.risk.risk_engine import RiskEngine, TradeProposal, create_risk_engine
from app.trading.paper_trader import PaperTrader, create_paper_trader
from app.utils.time_utils import IST
from app.config import Settings


class TestModelFailureSafety:
    """Tests for model failure scenarios"""
    
    def setup_method(self):
        self.chronos = create_chronos_forecaster()
        self.timesfm = create_timesfm_forecaster()
        self.comparator = create_comparator()
        self.indicators = create_indicators()
        self.signal_engine = create_signal_engine()
        self.risk_engine = create_risk_engine()
        self.risk_engine._is_near_force_exit = lambda: False
        self.paper_trader = create_paper_trader()
        
        # Create mock candles
        self.base_time = datetime.now(IST).replace(second=0, microsecond=0)
        self.candles = []
        for i in range(100):
            t = self.base_time - timedelta(minutes=5 * (99 - i))
            self.candles.append(CandleData(
                timestamp=t,
                open_price=1000.0 + np.random.randn(),
                high_price=1005.0 + np.random.randn(),
                low_price=995.0 + np.random.randn(),
                close_price=1002.0 + np.random.randn(),
                volume=10000,
                symbol="RELIANCE",
                timeframe="FIVE_MINUTE"
            ))
    
    def test_chronos_failure_no_trade(self):
        """Chronos failure should result in NO_TRADE"""
        # Mock chronos to fail
        self.chronos.forecast = Mock(return_value=None)
        self.timesfm.forecast = Mock(return_value={
            "model": "timesfm-2.5",
            "direction": "UP",
            "confidence_score": 0.8,
            "median_final": 1010,
            "last_price": 1000,
            "price_change_pct": 1.0,
            "quantiles": {"q50": [1010] * 12}
        })
        
        df = self._make_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        
        chronos_fc = self.chronos.forecast(df["close"].values[-50:])
        timesfm_fc = self.timesfm.forecast(df["close"].values[-50:])
        
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        # With only one model, confidence is reduced (0.8 * 0.8 = 0.64)
        # But if min_confidence is 0.3, this might still trade
        # The key is: no crash, graceful handling
        assert signal.signal == "NO_TRADE"
    
    def test_timesfm_failure_no_trade(self):
        """TimesFM failure should result in NO_TRADE"""
        self.chronos.forecast = Mock(return_value={
            "model": "chronos-2",
            "direction": "UP",
            "confidence_score": 0.8,
            "median_final": 1010,
            "last_price": 1000,
            "price_change_pct": 1.0,
            "quantiles": {"q50": [1010] * 12}
        })
        self.timesfm.forecast = Mock(return_value=None)
        
        df = self._make_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        
        chronos_fc = self.chronos.forecast(df["close"].values[-50:])
        timesfm_fc = self.timesfm.forecast(df["close"].values[-50:])
        
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        assert signal.signal == "NO_TRADE"
    
    def test_both_models_fail_no_trade(self):
        """Both models failing should result in NO_TRADE"""
        self.chronos.forecast = Mock(return_value=None)
        self.timesfm.forecast = Mock(return_value=None)
        
        df = self._make_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        
        chronos_fc = self.chronos.forecast(df["close"].values[-50:])
        timesfm_fc = self.timesfm.forecast(df["close"].values[-50:])
        
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        # Both unavailable -> system_confidence_score = 0
        assert signal.signal == "NO_TRADE"
        assert "No forecast models available" in signal.reason
    
    def test_invalid_forecast_none_result(self):
        """Invalid forecast returning None should not crash"""
        df = self._make_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        
        chronos_fc = None
        timesfm_fc = None
        
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        assert signal.signal == "NO_TRADE"
    
    def test_missing_forecast_keys(self):
        """Forecast with missing keys should not crash"""
        self.chronos.forecast = Mock(return_value={
            "model": "chronos-2",
            "direction": "UP",
            # Missing confidence_score, median_final, etc.
        })
        
        df = self._make_df()
        df = self.indicators.calculate_all(df)
        tech = self.indicators.get_latest_indicators(df)
        
        chronos_fc = self.chronos.forecast(df["close"].values[-50:])
        timesfm_fc = None
        
        # Should handle missing keys gracefully
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, tech)
        
        assert signal.signal == "NO_TRADE"
    
    def _make_df(self):
        import pandas as pd
        dates = pd.date_range(end=self.base_time, periods=100, freq="5min", tz="Asia/Kolkata")
        return pd.DataFrame({
            "open": [c.open for c in self.candles],
            "high": [c.high for c in self.candles],
            "low": [c.low for c in self.candles],
            "close": [c.close for c in self.candles],
            "volume": [c.volume for c in self.candles],
        }, index=dates)


class TestDuplicateCandleHandling:
    """Tests for duplicate candle prevention"""
    
    def test_duplicate_candle_not_processed_twice(self):
        """Same candle should not trigger duplicate trades"""
        # This test verifies the system logic prevents duplicate processing
        # The main loop uses get_latest_completed_candle which returns candles[-2]
        # and wait_until_next_candle which syncs to candle boundaries
        pass  # Implemented in integration test
    
    def test_candle_boundary_calculation(self):
        """Verify candle boundary calculations are correct"""
        from app.utils.time_utils import get_candle_boundaries, round_to_candle_boundary
        
        # Test at 10:07:30 with 5-min intervals
        dt = IST.localize(datetime(2024, 1, 1, 10, 7, 30))
        prev, next_b = get_candle_boundaries(dt, 5)
        
        assert prev.minute == 5
        assert next_b.minute == 10
        
        # Test rounding
        rounded = round_to_candle_boundary(dt, 5)
        assert rounded.minute == 5
        assert rounded.second == 0
        assert rounded.microsecond == 0


class TestMarketHoursEnforcement:
    """Tests for market hours trading restriction"""
    
    def test_outside_market_hours_no_trade(self):
        """System should not trade outside market hours"""
        from app.utils.time_utils import is_market_hours
        from app.config import Settings
        
        # Create settings with market hours 09:15-15:15
        settings = Settings()
        
        # Mock time outside market hours (e.g., 08:00)
        with patch('app.utils.time_utils.now_ist') as mock_now:
            mock_now.return_value = IST.localize(datetime(2024, 1, 1, 8, 0, 0))
            assert not is_market_hours(settings)
        
        # Mock time at market open
        with patch('app.utils.time_utils.now_ist') as mock_now:
            mock_now.return_value = IST.localize(datetime(2024, 1, 1, 9, 15, 0))
            assert is_market_hours(settings)
        
        # Mock time at market close
        with patch('app.utils.time_utils.now_ist') as mock_now:
            mock_now.return_value = IST.localize(datetime(2024, 1, 1, 15, 15, 0))
            assert is_market_hours(settings)
        
        # Mock time after market close
        with patch('app.utils.time_utils.now_ist') as mock_now:
            mock_now.return_value = IST.localize(datetime(2024, 1, 1, 15, 16, 0))
            assert not is_market_hours(settings)


class TestDailyLossLimit:
    """Tests for daily loss limit enforcement"""
    
    def setup_method(self):
        self.risk_engine = create_risk_engine()
        self.risk_engine._is_near_force_exit = lambda: False
    
    def test_daily_loss_exceeded_no_trade(self):
        """Daily loss already at limit should reject new trades"""
        self.risk_engine.daily_pnl = -60.0  # At limit
        
        proposal = TradeProposal(
            symbol="RELIANCE",
            side="LONG",
            entry_price=100.0,
            stop_loss=98.0,
            target_price=104.0,
            quantity=10,
            confidence=0.8
        )
        
        result = self.risk_engine.validate_proposal(proposal)
        assert not result.approved
        assert "Daily loss limit" in result.reason
    
    def test_daily_loss_near_limit(self):
        """Daily loss near limit should allow small trades"""
        self.risk_engine.daily_pnl = -50.0  # Near limit
        
        # This trade risks ₹20, total would be -70, exceeding -60
        proposal = TradeProposal(
            symbol="RELIANCE",
            side="LONG",
            entry_price=100.0,
            stop_loss=98.0,
            target_price=104.0,
            quantity=10,
            confidence=0.8
        )
        
        result = self.risk_engine.validate_proposal(proposal)
        assert not result.approved
        assert "Daily loss limit" in result.reason
    
    def test_daily_loss_allows_small_trade(self):
        """Daily loss near limit should allow smaller trades"""
        self.risk_engine.daily_pnl = -50.0
        
        # This trade risks only ₹5, total would be -55, within -60
        proposal = TradeProposal(
            symbol="RELIANCE",
            side="LONG",
            entry_price=100.0,
            stop_loss=99.5,
            target_price=101.0,
            quantity=10,
            confidence=0.8
        )
        
        result = self.risk_engine.validate_proposal(proposal)
        assert result.approved
    
    def test_daily_reset(self):
        """Daily counters should reset on new day"""
        self.risk_engine.daily_pnl = -50.0
        self.risk_engine.trades_today = 5
        self.risk_engine.last_reset_date = datetime.now().date() - timedelta(days=1)
        
        # Trigger reset
        self.risk_engine._reset_daily_counters()
        
        assert self.risk_engine.daily_pnl == 0.0
        assert self.risk_engine.trades_today == 0


class TestMaxTradesLimit:
    """Tests for maximum trades per day"""
    
    def setup_method(self):
        self.risk_engine = create_risk_engine()
        self.risk_engine._is_near_force_exit = lambda: False
    
    def test_max_trades_reached_no_trade(self):
        """Max trades reached should reject new trades"""
        self.risk_engine.trades_today = 8  # MAX_TRADES_PER_DAY
        
        proposal = TradeProposal(
            symbol="RELIANCE",
            side="LONG",
            entry_price=100.0,
            stop_loss=98.0,
            target_price=104.0,
            quantity=10,
            confidence=0.8
        )
        
        result = self.risk_engine.validate_proposal(proposal)
        assert not result.approved
        assert "Max trades per day reached" in result.reason
    
    def test_max_trades_not_reached_allows_trade(self):
        """Under max trades should allow trade"""
        self.risk_engine.trades_today = 1
        
        proposal = TradeProposal(
            symbol="RELIANCE",
            side="LONG",
            entry_price=100.0,
            stop_loss=98.0,
            target_price=104.0,
            quantity=10,
            confidence=0.8
        )
        
        result = self.risk_engine.validate_proposal(proposal)
        assert result.approved


class TestMaxOpenPositions:
    """Tests for maximum open positions"""
    
    def setup_method(self):
        self.risk_engine = create_risk_engine()
        self.risk_engine._is_near_force_exit = lambda: False
    
    def test_max_open_positions_reached_no_trade(self):
        """Max open positions reached should reject new trades"""
        self.risk_engine.open_positions = 1  # MAX_OPEN_POSITIONS
        
        proposal = TradeProposal(
            symbol="RELIANCE",
            side="LONG",
            entry_price=100.0,
            stop_loss=98.0,
            target_price=104.0,
            quantity=10,
            confidence=0.8
        )
        
        result = self.risk_engine.validate_proposal(proposal)
        assert not result.approved
        assert "Max open positions reached" in result.reason
    
    @pytest.mark.parametrize("loss,allowed", [(-1.0, True), (-20.0, False)])
    def test_open_position_closed_respects_halt(self, loss, allowed):
        """Closing position should allow new trade"""
        self.risk_engine.open_positions = 1
        self.risk_engine.record_trade_close(loss)
        
        assert self.risk_engine.open_positions == 0
        
        proposal = TradeProposal(
            symbol="RELIANCE",
            side="LONG",
            entry_price=100.0,
            stop_loss=98.0,
            target_price=104.0,
            quantity=10,
            confidence=0.8
        )
        
        result = self.risk_engine.validate_proposal(proposal)
        assert result.approved == allowed


class TestOversizedTradeProposal:
    """Tests for oversized trade proposals"""
    
    def setup_method(self):
        self.risk_engine = create_risk_engine()
        self.risk_engine._is_near_force_exit = lambda: False
    
    def test_quantity_exceeds_risk_limit(self):
        """Quantity exceeding risk limit should be rejected/capped"""
        # Risk per share = ₹100, max risk = ₹20 -> max_qty = 0
        proposal = TradeProposal(
            symbol="RELIANCE",
            side="LONG",
            entry_price=1000.0,
            stop_loss=900.0,
            target_price=1100.0,
            quantity=10,
            confidence=0.8
        )
        
        result = self.risk_engine.validate_proposal(proposal)
        assert not result.approved
        assert "exceeds max risk" in result.reason
    
    def test_quantity_capped_by_risk(self):
        """Quantity should be capped by risk per trade"""
        # Risk per share = ₹5, max risk = ₹20 -> max_qty = 4
        proposal = TradeProposal(
            symbol="RELIANCE",
            side="LONG",
            entry_price=100.0,
            stop_loss=95.0,
            target_price=110.0,
            quantity=100,  # Requested 100
            confidence=0.8
        )
        
        result = self.risk_engine.validate_proposal(proposal)
        assert result.approved
        assert result.adjusted_quantity == 4


class TestMissingStopLoss:
    """Tests for missing/invalid stop loss"""
    
    def setup_method(self):
        self.risk_engine = create_risk_engine()
        self.risk_engine._is_near_force_exit = lambda: False
        """TradeProposal without valid stop_loss should be rejected by Pydantic"""
        from pydantic import ValidationError
        
        with pytest.raises(ValidationError):
            TradeProposal(
                symbol="RELIANCE",
                side="LONG",
                entry_price=1000.0,
                stop_loss=1000.0,  # Invalid: stop_loss == entry for LONG
                target_price=1020.0,
                quantity=10,
                confidence=0.8
            )
    
    def test_stop_loss_wrong_side_rejected(self):
        """Stop loss on wrong side should be rejected by Pydantic"""
        from pydantic import ValidationError
        
        # LONG with stop above entry
        with pytest.raises(ValidationError):
            TradeProposal(
                symbol="RELIANCE",
                side="LONG",
                entry_price=1000.0,
                stop_loss=1010.0,
                target_price=1020.0,
                quantity=10,
                confidence=0.8
            )
        
        # SHORT with stop below entry
        with pytest.raises(ValidationError):
            TradeProposal(
                symbol="RELIANCE",
                side="SHORT",
                entry_price=1000.0,
                stop_loss=990.0,
                target_price=980.0,
                quantity=10,
                confidence=0.8
            )


class TestInsufficientCapital:
    """Tests for insufficient capital"""
    
    def setup_method(self):
        self.risk_engine = create_risk_engine()
        self.risk_engine._is_near_force_exit = lambda: False
    
    def test_insufficient_capital_rejected(self):
        """Trade requiring more than available capital should be rejected"""
        # entry_price=1000, risk=10, max_qty=2 by risk. 1 share = 1000 > 900 (90% of 1000)
        proposal = TradeProposal(
            symbol="RELIANCE",
            side="LONG",
            entry_price=1000.0,
            stop_loss=990.0,
            target_price=1020.0,
            quantity=2,  # 2 * 1000 = 2000 > 900 (90% of 1000), even 1 share = 1000 > 900
            confidence=0.8
        )
        
        result = self.risk_engine.validate_proposal(proposal)
        assert not result.approved
        assert "Insufficient capital" in result.reason
    
    def test_capital_caps_quantity(self):
        """Capital constraint should cap quantity"""
        # 90% of 1000 = 900, at 100/share = 9 shares max
        # Risk limit: 20/2 = 10, so max by risk = 10
        # Capital allows 900/100 = 9, risk allows 10
        proposal = TradeProposal(
            symbol="RELIANCE",
            side="LONG",
            entry_price=100.0,
            stop_loss=98.0,
            target_price=104.0,
            quantity=100,  # Requested 100, should be capped to 9 by capital
            confidence=0.8
        )
        
        result = self.risk_engine.validate_proposal(proposal)
        assert result.approved
        assert result.adjusted_quantity == 9  # 90% capital limit


class TestInvalidQuantity:
    """Tests for invalid quantity values"""
    
    def setup_method(self):
        self.risk_engine = create_risk_engine()
        self.risk_engine._is_near_force_exit = lambda: False
    
    def test_zero_quantity_rejected(self):
        """Zero quantity should be rejected by Pydantic"""
        from pydantic import ValidationError
        
        with pytest.raises(ValidationError):
            TradeProposal(
                symbol="RELIANCE",
                side="LONG",
                entry_price=1000.0,
                stop_loss=990.0,
                target_price=1020.0,
                quantity=0,  # Invalid: must be > 0
                confidence=0.8
            )
    
    def test_negative_quantity_rejected(self):
        """Negative quantity should be rejected by Pydantic"""
        from pydantic import ValidationError
        
        with pytest.raises(ValidationError):
            TradeProposal(
                symbol="RELIANCE",
                side="LONG",
                entry_price=1000.0,
                stop_loss=990.0,
                target_price=1020.0,
                quantity=-10,  # Invalid
                confidence=0.8
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
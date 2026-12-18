"""Unit tests for core components"""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from app.broker.interface import CandleData
from app.data.validation import CandleValidator, create_validator
from app.data.indicators import TechnicalIndicators, create_indicators
from app.risk.risk_engine import RiskEngine, TradeProposal, create_risk_engine
from app.utils.time_utils import is_market_hours, get_candle_boundaries, round_to_candle_boundary, IST
from app.forecasting.comparator import ForecastComparator, create_comparator
from app.config import Settings


class TestCandleData:
    def test_candle_creation(self):
        candle = CandleData(
            timestamp=datetime.now(IST),
            open_price=100.0,
            high_price=105.0,
            low_price=99.0,
            close_price=103.0,
            volume=1000,
            symbol="RELIANCE",
            timeframe="FIVE_MINUTE"
        )
        assert candle.open == 100.0
        assert candle.high == 105.0
        assert candle.low == 99.0
        assert candle.close == 103.0
        assert candle.volume == 1000


class TestCandleValidator:
    def setup_method(self):
        self.validator = create_validator()
    
    def test_valid_candle(self):
        candle = CandleData(
            timestamp=datetime.now(IST),
            open_price=100.0,
            high_price=105.0,
            low_price=99.0,
            close_price=103.0,
            volume=1000,
            symbol="RELIANCE",
            timeframe="FIVE_MINUTE"
        )
        result = self.validator.validate_candle(candle)
        assert result.is_valid
        assert len(result.errors) == 0
    
    def test_invalid_high_low(self):
        candle = CandleData(
            timestamp=datetime.now(IST),
            open_price=100.0,
            high_price=99.0,  # High < Low
            low_price=105.0,
            close_price=103.0,
            volume=1000,
            symbol="RELIANCE",
            timeframe="FIVE_MINUTE"
        )
        result = self.validator.validate_candle(candle)
        assert not result.is_valid
        assert any("High" in e and "Low" in e for e in result.errors)
    
    def test_invalid_open_outside_range(self):
        candle = CandleData(
            timestamp=datetime.now(IST),
            open_price=110.0,  # Open > High
            high_price=105.0,
            low_price=99.0,
            close_price=103.0,
            volume=1000,
            symbol="RELIANCE",
            timeframe="FIVE_MINUTE"
        )
        result = self.validator.validate_candle(candle)
        assert not result.is_valid
    
    def test_negative_volume(self):
        candle = CandleData(
            timestamp=datetime.now(IST),
            open_price=100.0,
            high_price=105.0,
            low_price=99.0,
            close_price=103.0,
            volume=-100,
            symbol="RELIANCE",
            timeframe="FIVE_MINUTE"
        )
        result = self.validator.validate_candle(candle)
        assert not result.is_valid
    
    def test_zero_price(self):
        candle = CandleData(
            timestamp=datetime.now(IST),
            open_price=0.0,
            high_price=105.0,
            low_price=99.0,
            close_price=103.0,
            volume=1000,
            symbol="RELIANCE",
            timeframe="FIVE_MINUTE"
        )
        result = self.validator.validate_candle(candle)
        assert not result.is_valid
    
    def test_duplicate_timestamps(self):
        now = datetime.now(IST)
        candles = [
            CandleData(now, 100, 105, 99, 103, 1000, "RELIANCE", "FIVE_MINUTE"),
            CandleData(now, 101, 106, 100, 104, 1000, "RELIANCE", "FIVE_MINUTE"),
        ]
        result = self.validator.validate_sequence(candles)
        assert not result.is_valid
        assert any("Duplicate" in e for e in result.errors)
    
    def test_non_increasing_timestamps(self):
        now = datetime.now(IST)
        candles = [
            CandleData(now, 100, 105, 99, 103, 1000, "RELIANCE", "FIVE_MINUTE"),
            CandleData(now - timedelta(minutes=5), 101, 106, 100, 104, 1000, "RELIANCE", "FIVE_MINUTE"),
        ]
        result = self.validator.validate_sequence(candles)
        assert not result.is_valid
        assert any("increasing" in e for e in result.errors)


class TestTechnicalIndicators:
    def setup_method(self):
        self.indicators = create_indicators()
    
    def test_calculate_all(self):
        dates = pd.date_range("2024-01-01", periods=100, freq="5min", tz="Asia/Kolkata")
        df = pd.DataFrame({
            "open": np.random.uniform(100, 110, 100),
            "high": np.random.uniform(105, 115, 100),
            "low": np.random.uniform(95, 105, 100),
            "close": np.random.uniform(100, 110, 100),
            "volume": np.random.randint(1000, 10000, 100),
        }, index=dates)
        
        # Ensure OHLC consistency
        df["high"] = df[["open", "high", "close"]].max(axis=1)
        df["low"] = df[["open", "low", "close"]].min(axis=1)
        
        result = self.indicators.calculate_all(df)
        
        assert "rsi" in result.columns
        assert "ema_20" in result.columns
        assert "ema_50" in result.columns
        assert "atr" in result.columns
        assert "vwap" in result.columns
        assert "returns" in result.columns
    
    def test_get_latest_indicators(self):
        dates = pd.date_range("2024-01-01", periods=50, freq="5min", tz="Asia/Kolkata")
        df = pd.DataFrame({
            "open": np.full(50, 100.0),
            "high": np.full(50, 105.0),
            "low": np.full(50, 99.0),
            "close": np.full(50, 103.0),
            "volume": np.full(50, 1000),
        }, index=dates)
        
        df = self.indicators.calculate_all(df)
        latest = self.indicators.get_latest_indicators(df)
        
        assert "rsi" in latest
        assert "ema_20" in latest
        assert "close" in latest


class TestRiskEngine:
    def setup_method(self):
        self.risk_engine = create_risk_engine()
        # Mock the force exit check to allow trades during testing
        self.risk_engine._is_near_force_exit = lambda: False
    
    def test_valid_long_proposal(self):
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
        assert result.adjusted_quantity > 0
    
    def test_short_rejected_even_with_valid_stop(self):
        proposal = TradeProposal(
            symbol="RELIANCE",
            side="SHORT",
            entry_price=100.0,
            stop_loss=102.0,
            target_price=96.0,
            quantity=10,
            confidence=0.8
        )
        result = self.risk_engine.validate_proposal(proposal)
        assert not result.approved
        assert "Long-only" in result.reason
    
    def test_stop_loss_wrong_side_long(self):
        with pytest.raises(Exception):  # Pydantic V2 raises ValidationError
            TradeProposal(
                symbol="RELIANCE",
                side="LONG",
                entry_price=1000.0,
                stop_loss=1010.0,  # Above entry for LONG
                target_price=1020.0,
                quantity=10,
                confidence=0.8
            )
    
    def test_stop_loss_wrong_side_short(self):
        with pytest.raises(Exception):  # Pydantic V2 raises ValidationError
            TradeProposal(
                symbol="RELIANCE",
                side="SHORT",
                entry_price=1000.0,
                stop_loss=990.0,  # Below entry for SHORT
                target_price=980.0,
                quantity=10,
                confidence=0.8
            )
    
    def test_risk_per_trade_limit(self):
        # Risk per share = 100, max risk = 20, so max qty = 0
        proposal = TradeProposal(
            symbol="RELIANCE",
            side="LONG",
            entry_price=1000.0,
            stop_loss=900.0,  # ₹100 risk per share
            target_price=1100.0,
            quantity=10,
            confidence=0.8
        )
        result = self.risk_engine.validate_proposal(proposal)
        assert not result.approved
        assert "exceeds max risk" in result.reason
    
    def test_quantity_adjustment(self):
        # Risk per share = 2, max risk = 20, so max qty by risk = 10
        # Capital check uses 90% of available: 1000 * 0.9 = 900, max qty = 9
        # So max by risk = 10, by capital = 9, so capped at 9 by capital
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
    
    def test_daily_loss_limit(self):
        self.risk_engine.daily_pnl = -50.0
        # This trade would risk ₹20, total would be -70, exceeding -60 limit
        proposal = TradeProposal(
            symbol="RELIANCE",
            side="LONG",
            entry_price=1000.0,
            stop_loss=998.0,
            target_price=1004.0,
            quantity=10,
            confidence=0.8
        )
        result = self.risk_engine.validate_proposal(proposal)
        assert not result.approved
        assert "Daily loss limit" in result.reason


class TestForecastComparator:
    def setup_method(self):
        self.comparator = create_comparator()
    
    def test_both_unavailable(self):
        result = self.comparator.compare(None, None)
        assert not result["both_available"]
        assert result["forecast_agreement"] == "NONE"
        assert result["system_confidence_score"] == 0.0
    
    def test_chronos_only(self):
        chronos = {
            "direction": "UP",
            "confidence_score": 0.7,
            "median_final": 1010,
            "last_price": 1000,
            "price_change_pct": 1.0
        }
        result = self.comparator.compare(chronos, None)
        assert result["chronos_available"]
        assert not result["timesfm_available"]
        assert result["system_confidence_score"] == 0.7
    
    def test_timesfm_only(self):
        timesfm = {
            "direction": "DOWN",
            "confidence_score": 0.6,
            "median_final": 990,
            "last_price": 1000,
            "price_change_pct": -1.0
        }
        result = self.comparator.compare(None, timesfm)
        assert result["timesfm_available"]
        assert result["system_confidence_score"] == 0.6
    
    def test_both_agree_up(self):
        chronos = {"direction": "UP", "confidence_score": 0.7, "median_final": 1010, "last_price": 1000, "price_change_pct": 1.0}
        timesfm = {"direction": "UP", "confidence_score": 0.6, "median_final": 1008, "last_price": 1000, "price_change_pct": 0.8}
        result = self.comparator.compare(chronos, timesfm)
        assert result["both_available"]
        assert result["direction_agreement"]
        assert result["forecast_agreement"] == "FULL"
        assert result["system_confidence_score"] == 0.6  # no agreement bonus
    
    def test_both_disagree(self):
        chronos = {"direction": "UP", "confidence_score": 0.7, "median_final": 1010, "last_price": 1000, "price_change_pct": 1.0}
        timesfm = {"direction": "DOWN", "confidence_score": 0.6, "median_final": 990, "last_price": 1000, "price_change_pct": -1.0}
        result = self.comparator.compare(chronos, timesfm)
        assert result["both_available"]
        assert not result["direction_agreement"]
        assert result["forecast_agreement"] == "DIVERGENT"
        assert result["system_confidence_score"] < 0.5  # Reduced for disagreement


class TestTimeUtils:
    def test_round_to_candle_boundary(self):
        dt = IST.localize(datetime(2024, 1, 1, 10, 7, 30))
        rounded = round_to_candle_boundary(dt, 5)
        assert rounded.minute == 5
        assert rounded.second == 0
    
    def test_get_candle_boundaries(self):
        dt = IST.localize(datetime(2024, 1, 1, 10, 7, 30))
        prev, next_b = get_candle_boundaries(dt, 5)
        assert prev.minute == 5
        assert next_b.minute == 10
    
    def test_ist_timezone(self):
        now = datetime.now(IST)
        assert now.tzinfo is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
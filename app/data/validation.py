"""Data validation for candle data"""
from datetime import datetime, timedelta
from typing import Optional
import pandas as pd
import numpy as np

from app.broker.interface import CandleData
from app.config import get_settings

import logging

logger = logging.getLogger(__name__)


class ValidationResult:
    """Result of validation check"""
    def __init__(self, is_valid: bool, errors: list[str], warnings: list[str]):
        self.is_valid = is_valid
        self.errors = errors
        self.warnings = warnings
    
    def __bool__(self) -> bool:
        return self.is_valid
    
    def __repr__(self):
        return f"ValidationResult(valid={self.is_valid}, errors={len(self.errors)}, warnings={len(self.warnings)})"


class CandleValidator:
    """Validates candle data for quality and consistency"""
    
    def __init__(self):
        self.settings = get_settings()
        self.interval_minutes = self._get_interval_minutes()
    
    def _get_interval_minutes(self) -> int:
        mapping = {
            "ONE_MINUTE": 1,
            "FIVE_MINUTE": 5,
            "FIFTEEN_MINUTE": 15,
        }
        return mapping.get(self.settings.TIMEFRAME, 5)
    
    def validate_candle(self, candle: CandleData) -> ValidationResult:
        """Validate a single candle"""
        errors = []
        warnings = []
        
        # OHLC validation
        if candle.high < candle.low:
            errors.append(f"High ({candle.high}) < Low ({candle.low})")
        
        if candle.open < candle.low or candle.open > candle.high:
            errors.append(f"Open ({candle.open}) outside High/Low range")
        
        if candle.close < candle.low or candle.close > candle.high:
            errors.append(f"Close ({candle.close}) outside High/Low range")
        
        # Volume validation
        if candle.volume < 0:
            errors.append(f"Negative volume: {candle.volume}")
        elif candle.volume == 0:
            warnings.append("Zero volume candle")
        
        # Price validation (no negative or zero prices)
        for price_name, price_val in [("open", candle.open), ("high", candle.high), 
                                       ("low", candle.low), ("close", candle.close)]:
            if price_val <= 0:
                errors.append(f"Non-positive {price_name} price: {price_val}")
        
        # NaN checks
        for attr in ["open", "high", "low", "close", "volume"]:
            val = getattr(candle, attr)
            if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
                errors.append(f"NaN/Inf value in {attr}")
        
        return ValidationResult(len(errors) == 0, errors, warnings)
    
    def validate_sequence(self, candles: list[CandleData]) -> ValidationResult:
        """Validate a sequence of candles"""
        if not candles:
            return ValidationResult(False, ["Empty candle list"], [])
        
        errors = []
        warnings = []
        
        # Check ordering without sorting (preserve original order for duplicate detection)
        sorted_candles = candles
        
        # Check for duplicates
        timestamps = [c.timestamp for c in sorted_candles]
        if len(timestamps) != len(set(timestamps)):
            dup_count = len(timestamps) - len(set(timestamps))
            errors.append(f"Duplicate timestamps found: {dup_count}")
        
        # Check timestamp ordering
        for i in range(1, len(sorted_candles)):
            if sorted_candles[i].timestamp <= sorted_candles[i-1].timestamp:
                errors.append(f"Timestamp not strictly increasing at index {i}")
        
        # Check for gaps (missing candles)
        expected_interval = timedelta(minutes=self.interval_minutes)
        for i in range(1, len(sorted_candles)):
            actual_gap = sorted_candles[i].timestamp - sorted_candles[i-1].timestamp
            if actual_gap > expected_interval * 1.5:  # Allow 50% tolerance
                missing = int(actual_gap.total_seconds() / expected_interval.total_seconds()) - 1
                warnings.append(f"Possible {missing} missing candles between "
                               f"{sorted_candles[i-1].timestamp} and {sorted_candles[i].timestamp}")
        
        # Validate each candle individually
        for i, candle in enumerate(sorted_candles):
            result = self.validate_candle(candle)
            if not result.is_valid:
                errors.extend([f"Candle {i}: {e}" for e in result.errors])
            warnings.extend([f"Candle {i}: {w}" for w in result.warnings])
        
        return ValidationResult(len(errors) == 0, errors, warnings)
    
    def validate_dataframe(self, df: pd.DataFrame) -> ValidationResult:
        """Validate a pandas DataFrame of OHLCV data"""
        errors = []
        warnings = []
        
        required_columns = ["open", "high", "low", "close", "volume"]
        for col in required_columns:
            if col not in df.columns:
                errors.append(f"Missing required column: {col}")
        
        if errors:
            return ValidationResult(False, errors, warnings)
        
        if df.empty or not all(pd.api.types.is_numeric_dtype(df[c]) for c in required_columns):
            return ValidationResult(False, ["Expected numeric OHLCV records"], [])
        if not np.isfinite(df[required_columns].to_numpy(dtype=float)).all():
            errors.append("Nonfinite candle")
        # Check for NaN
        nan_cols = df[required_columns].columns[df[required_columns].isna().any()].tolist()
        if nan_cols:
            errors.append(f"NaN values in columns: {nan_cols}")
        
        # OHLC validation
        invalid_ohlc = df[(df["high"] < df["low"]) | 
                          (df["open"] < df["low"]) | (df["open"] > df["high"]) |
                          (df["close"] < df["low"]) | (df["close"] > df["high"])]
        if len(invalid_ohlc) > 0:
            errors.append(f"Invalid OHLC relationships in {len(invalid_ohlc)} rows")
        
        # Volume validation
        neg_volume = df[df["volume"] < 0]
        if len(neg_volume) > 0:
            errors.append(f"Negative volume in {len(neg_volume)} rows")
        
        zero_volume = df[df["volume"] == 0]
        if len(zero_volume) > 0:
            warnings.append(f"Zero volume in {len(zero_volume)} rows")
        
        # Price validation
        non_pos_price = df[(df["open"] <= 0) | (df["high"] <= 0) | 
                           (df["low"] <= 0) | (df["close"] <= 0)]
        if len(non_pos_price) > 0:
            errors.append(f"Non-positive prices in {len(non_pos_price)} rows")
        
        # Timestamp validation
        if not isinstance(df.index, pd.DatetimeIndex):
            errors.append("Index is not DatetimeIndex")
        else:
            # Check for duplicates
            if df.index.duplicated().any():
                errors.append("Duplicate timestamps in index")
            
            # Check ordering
            if not df.index.is_monotonic_increasing:
                errors.append("Timestamps not monotonically increasing")
        
        return ValidationResult(len(errors) == 0, errors, warnings)


def create_validator() -> CandleValidator:
    """Factory function to create CandleValidator"""
    return CandleValidator()
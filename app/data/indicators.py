"""Technical indicators calculation"""
import pandas as pd
import numpy as np
from typing import Optional

from app.config import get_settings

import logging

logger = logging.getLogger(__name__)


class TechnicalIndicators:
    """Calculate technical indicators from candle data"""
    
    def __init__(self):
        self.settings = get_settings()
    
    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all indicators and return DataFrame with indicators added"""
        if df.empty:
            return df
        
        df = df.copy()
        
        # Returns
        df["returns"] = df["close"].pct_change()
        df["log_returns"] = np.log(df["close"] / df["close"].shift(1))
        
        # RSI
        df["rsi"] = self._calculate_rsi(df["close"], period=14)
        
        # EMAs
        df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()
        df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()
        
        # ATR
        df["atr"] = self._calculate_atr(df, period=14)
        
        # VWAP (session-based, reset daily)
        df["vwap"] = self._calculate_vwap(df)
        
        # Volume indicators
        df["volume_sma_20"] = df["volume"].rolling(window=20).mean()
        df["volume_ratio"] = df["volume"] / df["volume_sma_20"]
        
        # Price relative to EMAs
        df["price_vs_ema20"] = (df["close"] - df["ema_20"]) / df["ema_20"]
        df["price_vs_ema50"] = (df["close"] - df["ema_50"]) / df["ema_50"]
        
        # EMA crossover signal
        df["ema_crossover"] = np.where(df["ema_20"] > df["ema_50"], 1, -1)
        df["ema_crossover_change"] = df["ema_crossover"].diff()
        
        return df
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Relative Strength Index"""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.ewm(com=period-1, adjust=False).mean()
        avg_loss = loss.ewm(com=period-1, adjust=False).mean()
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range"""
        high_low = df["high"] - df["low"]
        high_close = np.abs(df["high"] - df["close"].shift(1))
        low_close = np.abs(df["low"] - df["close"].shift(1))
        
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.ewm(com=period-1, adjust=False).mean()
        return atr
    
    def _calculate_vwap(self, df: pd.DataFrame) -> pd.Series:
        """Calculate Volume Weighted Average Price (session VWAP)"""
        # Typical price
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        
        # Group by date for session VWAP
        df["date"] = df.index.date
        vwap_values = []
        
        for date, group in df.groupby("date"):
            cum_vol = group["volume"].cumsum()
            cum_pv = (typical_price.loc[group.index] * group["volume"]).cumsum()
            session_vwap = cum_pv / cum_vol
            vwap_values.append(session_vwap)
        
        if vwap_values:
            return pd.concat(vwap_values).sort_index()
        return pd.Series(index=df.index, dtype=float)
    
    def get_latest_indicators(self, df: pd.DataFrame) -> dict:
        """Get latest indicator values as dictionary"""
        if df.empty:
            return {}
        
        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else None
        
        indicators = {
            "close": latest["close"],
            "returns": latest.get("returns", np.nan),
            "rsi": latest.get("rsi", np.nan),
            "ema_20": latest.get("ema_20", np.nan),
            "ema_50": latest.get("ema_50", np.nan),
            "atr": latest.get("atr", np.nan),
            "vwap": latest.get("vwap", np.nan),
            "volume": latest["volume"],
            "volume_ratio": latest.get("volume_ratio", np.nan),
            "price_vs_ema20": latest.get("price_vs_ema20", np.nan),
            "price_vs_ema50": latest.get("price_vs_ema50", np.nan),
            "ema_crossover": latest.get("ema_crossover", np.nan),
        }
        
        # Add previous values for comparison
        if prev is not None:
            indicators["prev_close"] = prev["close"]
            indicators["prev_rsi"] = prev.get("rsi", np.nan)
            indicators["prev_ema_crossover"] = prev.get("ema_crossover", np.nan)
        
        return indicators


def create_indicators() -> TechnicalIndicators:
    """Factory function to create TechnicalIndicators"""
    return TechnicalIndicators()
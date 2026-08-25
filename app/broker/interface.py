"""Broker interface definition"""
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional
import pandas as pd


class CandleData:
    """Normalized candle data structure"""
    def __init__(
        self,
        timestamp: datetime,
        open_price: float,
        high_price: float,
        low_price: float,
        close_price: float,
        volume: int,
        symbol: str,
        timeframe: str
    ):
        self.timestamp = timestamp
        self.open = open_price
        self.high = high_price
        self.low = low_price
        self.close = close_price
        self.volume = volume
        self.symbol = symbol
        self.timeframe = timeframe
    
    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp.isoformat(),
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "symbol": self.symbol,
            "timeframe": self.timeframe
        }
    
    def __repr__(self):
        return f"CandleData({self.symbol} {self.timeframe} {self.timestamp} O:{self.open} H:{self.high} L:{self.low} C:{self.close} V:{self.volume})"


class BrokerInterface(ABC):
    """Abstract interface for broker operations"""
    
    @abstractmethod
    def authenticate(self) -> bool:
        """Authenticate with the broker API"""
        pass
    
    @abstractmethod
    def get_historical_candles(
        self,
        symbol: str,
        symbol_token: str,
        exchange: str,
        interval: str,
        from_date: datetime,
        to_date: datetime
    ) -> list[CandleData]:
        """Fetch historical candle data"""
        pass
    
    @abstractmethod
    def get_latest_candle(
        self,
        symbol: str,
        symbol_token: str,
        exchange: str,
        interval: str
    ) -> Optional[CandleData]:
        """Get the most recent completed candle"""
        pass
    
    @abstractmethod
    def get_ltp(self, symbol: str, symbol_token: str, exchange: str) -> Optional[float]:
        """Get Last Traded Price"""
        pass
    
    @abstractmethod
    def is_market_open(self) -> bool:
        """Check if market is currently open"""
        pass
    
    @abstractmethod
    def close(self) -> None:
        """Close connections"""
        pass
"""Candle data fetching and normalization"""
from datetime import datetime, timedelta
from typing import Optional
import pandas as pd

from app.broker.interface import BrokerInterface, CandleData
from app.broker.angelone import AngelOneAdapter, create_angel_adapter
from app.config import get_settings
from app.utils.time_utils import get_candle_boundaries, round_to_candle_boundary

import logging

logger = logging.getLogger(__name__)


class CandleFetcher:
    """Manages candle data fetching and caching"""
    
    def __init__(self, broker: Optional[BrokerInterface] = None):
        self.settings = get_settings()
        self.broker = broker or create_angel_adapter()
        self._candle_cache: dict[str, list[CandleData]] = {}
    
    def fetch_historical(
        self,
        days_back: int = 30,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None
    ) -> list[CandleData]:
        """Fetch historical candles for backtesting"""
        symbol = symbol or self.settings.SYMBOL
        timeframe = timeframe or self.settings.TIMEFRAME
        token = self.settings.SYMBOL_TOKEN
        exchange = self.settings.MARKET
        
        to_date = datetime.now()
        from_date = to_date - timedelta(days=days_back)
        
        logger.info(f"Fetching {days_back} days of {timeframe} candles for {symbol}")
        
        candles = self.broker.get_historical_candles(
            symbol=symbol,
            symbol_token=token,
            exchange=exchange,
            interval=timeframe,
            from_date=from_date,
            to_date=to_date
        )
        
        cache_key = f"{symbol}_{timeframe}"
        self._candle_cache[cache_key] = candles
        
        logger.info(f"Fetched {len(candles)} candles")
        return candles
    
    def get_latest_completed_candle(
        self,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None
    ) -> Optional[CandleData]:
        """Get the latest completed candle"""
        symbol = symbol or self.settings.SYMBOL
        timeframe = timeframe or self.settings.TIMEFRAME
        token = self.settings.SYMBOL_TOKEN
        exchange = self.settings.MARKET
        
        return self.broker.get_latest_candle(symbol, token, exchange, timeframe)
    
    def get_candles_dataframe(self, candles: list[CandleData]) -> pd.DataFrame:
        """Convert candles to pandas DataFrame"""
        if not candles:
            return pd.DataFrame()
        
        data = []
        for c in candles:
            data.append({
                "timestamp": c.timestamp,
                "open": c.open,
                "high": c.high,
                "low": c.low,
                "close": c.close,
                "volume": c.volume
            })
        
        df = pd.DataFrame(data)
        df.set_index("timestamp", inplace=True)
        df.sort_index(inplace=True)
        return df
    
    def save_candles_csv(self, candles: list[CandleData], filepath: str) -> None:
        """Save candles to CSV"""
        df = self.get_candles_dataframe(candles)
        if not df.empty:
            df.to_csv(filepath)
            logger.info(f"Saved {len(df)} candles to {filepath}")
    
    def load_candles_csv(self, filepath: str) -> list[CandleData]:
        """Load candles from CSV"""
        df = pd.read_csv(filepath, index_col=0, parse_dates=True)
        candles = []
        for idx, row in df.iterrows():
            candles.append(CandleData(
                timestamp=idx.to_pydatetime(),
                open_price=row["open"],
                high_price=row["high"],
                low_price=row["low"],
                close_price=row["close"],
                volume=int(row["volume"]),
                symbol=self.settings.SYMBOL,
                timeframe=self.settings.TIMEFRAME
            ))
        return candles


def create_candle_fetcher(broker=None) -> CandleFetcher:
    """Factory function to create CandleFetcher"""
    return CandleFetcher(broker)
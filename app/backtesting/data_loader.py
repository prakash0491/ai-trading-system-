"""Historical data loading and validation for backtesting"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
import pytz

from app.config import get_settings
from app.data.validation import CandleValidator, create_validator
from app.utils.time_utils import IST
from app.broker.angelone import AngelOneAdapter, create_angel_adapter

import logging

logger = logging.getLogger(__name__)


EXPECTED_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


def _get_cache_filename(symbol: str, timeframe: str) -> str:
    """Generate deterministic cache filename"""
    return f"{symbol}_{timeframe}.csv"


class HistoricalDataLoader:
    """Load and validate historical candle data from CSV or Angel One"""
    
    def __init__(self):
        self.settings = get_settings()
        self.validator = create_validator()
        self.timezone = IST
    
    def load_csv(
        self,
        filepath: str,
        timezone: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Load historical candles from CSV file
        
        Expected CSV format:
        timestamp,open,high,low,close,volume
        2024-01-01 09:15:00+05:30,1000.0,1005.0,998.0,1002.0,10000
        
        Timestamp should be parseable by pandas (ISO format with timezone preferred)
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Historical data file not found: {filepath}")
        
        logger.info(f"Loading historical data from {filepath}")
        
        df = pd.read_csv(path)
        
        if df.empty:
            raise ValueError("Empty data")
        # Validate columns
        missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        # Parse timestamps
        df = self._parse_timestamps(df, timezone)
        
        # Validate data
        val_result = self.validator.validate_dataframe(df)
        if not val_result:
            raise ValueError(f"Data validation failed: {val_result.errors}")
        if val_result.warnings:
            for w in val_result.warnings:
                logger.warning(f"Data warning: {w}")
        
        # Sort by timestamp
        df = df.sort_index()
        
        logger.info(f"Loaded {len(df)} candles from {df.index[0]} to {df.index[-1]}")
        
        return df
    
    def _parse_timestamps(self, df: pd.DataFrame, timezone: Optional[str]) -> pd.DataFrame:
        """Parse and normalize timestamps to IST"""
        df = df.copy()
        
        # Naive timestamps belong to the declared source, never silently to UTC.
        timestamps = pd.to_datetime(df["timestamp"], errors="raise")
        if timestamps.dt.tz is None:
            timestamps = timestamps.dt.tz_localize(timezone or self.timezone,
                                                   ambiguous="raise", nonexistent="raise")
        df["timestamp"] = timestamps.dt.tz_convert(IST)
        return df.set_index("timestamp")

    def get_market_hours_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter to market hours only (09:15-15:15 IST)"""
        market_open = pd.Timestamp("09:15").time()
        market_close = pd.Timestamp("15:15").time()
        
        mask = (df.index.time >= market_open) & (df.index.time <= market_close)
        return df[mask]
    
    def load_or_fetch(
        self,
        symbol: Optional[str] = None,
        timeframe: Optional[str] = None,
        days: int = 60,
        force_refresh: bool = False
    ) -> pd.DataFrame:
        """
        Load from cache or fetch from Angel One
        
        Args:
            symbol: Trading symbol (default from settings)
            timeframe: Candle timeframe (default from settings)
            days: Number of days of history to fetch
            force_refresh: If True, ignore cache and fetch fresh
            
        Returns:
            DataFrame with historical data
        """
        symbol = symbol or self.settings.SYMBOL
        timeframe = timeframe or self.settings.TIMEFRAME
        
        cache_dir = self.settings.HISTORICAL_DATA_DIR
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / _get_cache_filename(symbol, timeframe)
        
        # Try to load from cache
        if cache_file.exists() and not force_refresh:
            logger.info(f"Loading cached data from {cache_file}")
            df = self.load_csv(str(cache_file))
            
            # Check if cache has enough recent data
            if len(df) > 0:
                last_date = df.index[-1]
                days_old = (datetime.now(IST) - last_date).days
                if days_old <= 1:  # Cache is fresh enough
                    logger.info(f"Cache is fresh (last update: {last_date})")
                    return df
                logger.info(f"Cache is {days_old} days old, refreshing...")
        
        # Fetch from Angel One
        logger.info(f"Fetching {days} days of {timeframe} data for {symbol} from Angel One...")
        df = self._fetch_from_angel(symbol, timeframe, days)
        
        if df is not None and len(df) > 0:
            # Save to cache
            self._save_cache(df, cache_file)
            return df
        else:
            raise RuntimeError(f"Failed to fetch data for {symbol} {timeframe}")
    
    def _fetch_from_angel(
        self,
        symbol: str,
        timeframe: str,
        days: int
    ) -> Optional[pd.DataFrame]:
        """Fetch historical data from Angel One SmartAPI"""
        adapter = create_angel_adapter()
        
        if not adapter.authenticate():
            logger.error("Angel One authentication failed")
            return None
        
        try:
            token = self.settings.SYMBOL_TOKEN
            exchange = self.settings.MARKET
            
            to_date = datetime.now(IST)
            from_date = to_date - timedelta(days=days)
            
            candles = adapter.get_historical_candles(
                symbol=symbol,
                symbol_token=token,
                exchange=exchange,
                interval=timeframe,
                from_date=from_date,
                to_date=to_date
            )
            
            if not candles:
                logger.warning("No candles returned from Angel One")
                return None
            
            # Convert to DataFrame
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
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(IST)
            df = df.set_index("timestamp")
            df = df.sort_index()
            
            # Validate
            val_result = self.validator.validate_dataframe(df)
            if not val_result:
                logger.error(f"Fetched data validation failed: {val_result.errors}")
                return None
            
            # Filter to market hours
            df = self.get_market_hours_data(df)
            
            logger.info(f"Fetched {len(df)} candles from {df.index[0]} to {df.index[-1]}")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching from Angel One: {e}")
            return None
        finally:
            adapter.close()
    
    def _save_cache(self, df: pd.DataFrame, cache_file: Path):
        """Save DataFrame to cache CSV"""
        try:
            # Prepare for CSV
            csv_df = df.reset_index()
            # Rename index column to timestamp
            if csv_df.columns[0] != 'timestamp':
                csv_df = csv_df.rename(columns={csv_df.columns[0]: 'timestamp'})
            
            csv_df["timestamp"] = pd.to_datetime(csv_df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S%z")
            csv_df.to_csv(cache_file, index=False)
            logger.info(f"Saved cache to {cache_file}")
        except Exception as e:
            logger.warning(f"Failed to save cache: {e}")
    
    def get_market_hours_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter to market hours only (09:15-15:15 IST)"""
        market_open = pd.Timestamp("09:15").time()
        market_close = pd.Timestamp("15:15").time()
        
        mask = (df.index.time >= market_open) & (df.index.time <= market_close)
        return df[mask]


def _get_cache_filename(symbol: str, timeframe: str) -> str:
    """Generate deterministic cache filename"""
    return f"{symbol}_{timeframe}.csv"


def create_data_loader() -> HistoricalDataLoader:
    return HistoricalDataLoader()
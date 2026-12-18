"""Angel One SmartAPI adapter for historical market data"""
import logging
from datetime import datetime, timedelta
from typing import Optional
import pandas as pd


from app.config import get_settings
from app.broker.interface import BrokerInterface, CandleData

logger = logging.getLogger(__name__)


class AngelOneAdapter(BrokerInterface):
    """Angel One SmartAPI adapter for fetching market data"""
    
    INTERVAL_MAP = {
        "ONE_MINUTE": "ONE_MINUTE",
        "FIVE_MINUTE": "FIVE_MINUTE",
        "FIFTEEN_MINUTE": "FIFTEEN_MINUTE",
    }
    
    def __init__(self):
        self.settings = get_settings()
        self.client: Optional[SmartConnect] = None
        self.auth_token: Optional[str] = None
        self.feed_token: Optional[str] = None
        self._authenticated = False
    
    def authenticate(self) -> bool:
        """Authenticate with Angel One SmartAPI"""
        try:
            from SmartApi import SmartConnect
            import pyotp
            # Use longer timeout for API calls
            self.client = SmartConnect(
                api_key=self.settings.ANGEL_API_KEY,
                timeout=30  # 30 second timeout for API calls
            )
            
            # Generate TOTP
            totp = pyotp.TOTP(self.settings.ANGEL_TOTP_SECRET).now()
            
            # Generate session
            data = self.client.generateSession(
                self.settings.ANGEL_CLIENT_ID,
                self.settings.ANGEL_PASSWORD,
                totp
            )
            
            if data.get("status") and data["data"]:
                self.auth_token = data["data"]["jwtToken"]
                refresh_token = data["data"]["refreshToken"]
                
                # Get feed token
                self.feed_token = self.client.getfeedToken()
                
                self._authenticated = True
                logger.info("Angel One authentication successful")
                return True
            else:
                logger.error(f"Authentication failed: {data.get('message', 'Unknown error')}")
                return False
                
        except Exception as e:
            logger.error(f"Angel One authentication error: {e}")
            return False
    
    def _ensure_authenticated(self) -> bool:
        if not self._authenticated:
            return self.authenticate()
        return True
    
    def _parse_candle_data(self, raw_data: list, symbol: str, timeframe: str) -> list[CandleData]:
        """Parse raw API response into CandleData objects"""
        candles = []
        for row in raw_data:
            try:
                # API returns: [timestamp, open, high, low, close, volume]
                timestamp_str = row[0]
                # Parse ISO format with timezone
                timestamp = pd.to_datetime(timestamp_str).to_pydatetime()
                
                candle = CandleData(
                    timestamp=timestamp,
                    open_price=float(row[1]),
                    high_price=float(row[2]),
                    low_price=float(row[3]),
                    close_price=float(row[4]),
                    volume=int(row[5]),
                    symbol=symbol,
                    timeframe=timeframe
                )
                candles.append(candle)
            except (IndexError, ValueError, TypeError) as e:
                logger.warning(f"Failed to parse candle row {row}: {e}")
                continue
        return candles
    
    def get_historical_candles(
        self,
        symbol: str,
        symbol_token: str,
        exchange: str,
        interval: str,
        from_date: datetime,
        to_date: datetime
    ) -> list[CandleData]:
        """Fetch historical candle data from Angel One"""
        if not self._ensure_authenticated():
            raise RuntimeError("Failed to authenticate with Angel One")
        
        try:
            historic_param = {
                "exchange": exchange,
                "symboltoken": symbol_token,
                "interval": self.INTERVAL_MAP.get(interval, interval),
                "fromdate": from_date.strftime("%Y-%m-%d %H:%M"),
                "todate": to_date.strftime("%Y-%m-%d %H:%M")
            }
            
            response = self.client.getCandleData(historic_param)
            
            if response.get("status") and response.get("data"):
                return self._parse_candle_data(response["data"], symbol, interval)
            else:
                logger.error(f"Historical data fetch failed: {response.get('message', 'No data')}")
                return []
                
        except Exception as e:
            logger.error(f"Error fetching historical candles: {e}")
            return []
    
    def get_latest_candle(
        self,
        symbol: str,
        symbol_token: str,
        exchange: str,
        interval: str
    ) -> Optional[CandleData]:
        """Get the most recent completed candle"""
        if not self._ensure_authenticated():
            return None
        
        try:
            # Get last 2 candles to ensure we have a completed one
            now = datetime.now()
            from_date = now - timedelta(minutes=30)
            
            candles = self.get_historical_candles(
                symbol, symbol_token, exchange, interval, from_date, now
            )
            
            if not candles:
                return None
            
            # Return the second-to-last candle (last completed)
            # The last candle may still be forming
            if len(candles) >= 2:
                return candles[-2]
            elif len(candles) == 1:
                # Only one candle available, check if it's completed
                candle = candles[0]
                expected_interval = self._get_interval_minutes(interval)
                candle_end = candle.timestamp + timedelta(minutes=expected_interval)
                if now >= candle_end:
                    return candle
            return None
            
        except Exception as e:
            logger.error(f"Error fetching latest candle: {e}")
            return None
    
    def _get_interval_minutes(self, interval: str) -> int:
        """Convert interval string to minutes"""
        mapping = {
            "ONE_MINUTE": 1,
            "FIVE_MINUTE": 5,
            "FIFTEEN_MINUTE": 15,
        }
        return mapping.get(interval, 5)
    
    def get_ltp(self, symbol: str, symbol_token: str, exchange: str) -> Optional[float]:
        """Get Last Traded Price"""
        if not self._ensure_authenticated():
            return None
        
        try:
            response = self.client.getMarketData("FULL", {exchange: [symbol_token]})
            if response.get("status") and response.get("data"):
                data = response["data"]
                if exchange in data and symbol_token in data[exchange]:
                    return float(data[exchange][symbol_token].get("ltp", 0))
            return None
        except Exception as e:
            logger.error(f"Error fetching LTP: {e}")
            return None
    
    def is_market_open(self) -> bool:
        """Check if market is currently open (IST)"""
        from app.utils.time_utils import is_market_hours
        return is_market_hours(self.settings)
    
    def close(self) -> None:
        """Close connections"""
        if self.client and self.auth_token:
            try:
                self.client.terminateSession(self.settings.ANGEL_CLIENT_ID)
                logger.info("Angel One session terminated")
            except Exception as e:
                logger.warning(f"Error terminating session: {e}")
        self._authenticated = False


def create_angel_adapter() -> AngelOneAdapter:
    """Factory function to create Angel One adapter"""
    return AngelOneAdapter()
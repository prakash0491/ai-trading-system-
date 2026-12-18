"""Application configuration using Pydantic Settings"""
from pathlib import Path
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal


class Settings(BaseSettings):
    # Environment
    ENVIRONMENT: Literal["development", "production"] = "development"
    PAPER_TRADING: bool = Field(default=True, frozen=True)

    @field_validator("PAPER_TRADING")
    @classmethod
    def paper_only(cls, value):
        if not value:
            raise ValueError("Only paper trading is supported")
        return value
    
    # Market Configuration
    MARKET: str = "NSE"
    SYMBOL: str = "RELIANCE"
    SYMBOL_TOKEN: str = "2885"  # RELIANCE token for NSE
    TIMEFRAME: Literal["ONE_MINUTE", "FIVE_MINUTE", "FIFTEEN_MINUTE"] = "FIVE_MINUTE"
    
    # Angel One Credentials (from .env)
    ANGEL_API_KEY: str = Field(default="", description="Angel One API Key")
    ANGEL_CLIENT_ID: str = Field(default="", description="Angel One Client ID")
    ANGEL_PASSWORD: str = Field(default="", description="Angel One Password/MPIN")
    ANGEL_TOTP_SECRET: str = Field(default="", description="Angel One TOTP Secret for 2FA")
    
# Model Configuration
    CHRONOS_MODEL: str = "amazon/chronos-2"
    CHRONOS_REVISION: str = "915ec4364a8c2ad819c5cbfaf17fb092943969b0"
    TIMESFM_REVISION: str = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
    CHRONOS_DEVICE: str = "cpu"
    CHRONOS_CONTEXT_LENGTH: int = 512
    CHRONOS_PREDICTION_LENGTH: int = 12  # 12 * 5min = 60min ahead
    
    TIMESFM_MODEL: str = "google/timesfm-2.5-200m-pytorch"
    TIMESFM_DEVICE: str = "cpu"
    TIMESFM_CONTEXT_LENGTH: int = 512
    TIMESFM_PREDICTION_LENGTH: int = 12
    
    # Strategy Configuration
    FORECAST_HORIZON: int = 12  # 12 * 5min = 60min
    MAX_HOLDING_CANDLES: int = Field(default=12, gt=0)  # Maximum holding period in candles
    
    # FinBERT Configuration
    FINBERT_ENABLED: bool = False  # Disabled - no news source implemented
    FINBERT_MODEL: str = "ProsusAI/finbert"
    FINBERT_DEVICE: str = "cpu"
    
    # Risk Configuration
    MAX_RISK_PER_TRADE: float = 20.0  # INR
    DAILY_LOSS_LIMIT: float = 60.0  # INR
    MAX_TRADES_PER_DAY: int = 8
    MAX_OPEN_POSITIONS: int = 1
    FORCE_EXIT_TIME: str = Field(default="15:00", pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")  # IST
    
    # Capital Configuration
    INITIAL_CAPITAL: float = Field(default=1000.0, gt=0, allow_inf_nan=False)  # INR
    
    # Data Paths
    DATA_DIR: Path = Path("data")
    HISTORICAL_DATA_DIR: Path = Path("data/historical")
    TRADES_CSV: Path = Path("data/trades.csv")
    
    # Market Hours (IST)
    MARKET_OPEN: str = "09:15"
    MARKET_CLOSE: str = "15:15"  # end of simulation window, not a broker deadline
    
    # Logging
    LOG_LEVEL: str = "INFO"
    CONSOLE_LOG: bool = True
    
    # Timezone
    TIMEZONE: str = "Asia/Kolkata"
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore"
    )


settings = Settings()


def get_settings() -> Settings:
    return settings
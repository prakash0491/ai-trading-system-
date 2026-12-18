"""Application configuration using Pydantic Settings"""
from pathlib import Path
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal


class Settings(BaseSettings):
    # Environment
    ENVIRONMENT: Literal["development", "paper"] = "development"
    PAPER_TRADING: bool = Field(default=True, frozen=True)

    @field_validator("FINBERT_ENABLED", check_fields=False)
    @classmethod
    def no_unverified_news(cls, enabled):
        if enabled:
            raise ValueError("FinBERT is disabled until point-in-time news is available")
        return enabled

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
    CHRONOS_CONTEXT_LENGTH: int = Field(default=512, gt=0)
    CHRONOS_PREDICTION_LENGTH: int = Field(default=12, gt=0)  # 12 * 5min = 60min ahead
    
    TIMESFM_MODEL: str = "google/timesfm-2.5-200m-pytorch"
    TIMESFM_DEVICE: str = "cpu"
    TIMESFM_CONTEXT_LENGTH: int = Field(default=512, gt=0)
    TIMESFM_PREDICTION_LENGTH: int = Field(default=12, gt=0)
    
    # Strategy Configuration
    FORECAST_HORIZON: int = Field(default=12, gt=0)  # 12 * 5min = 60min
    MAX_HOLDING_CANDLES: int = Field(default=12, gt=0)  # Maximum holding period in candles
    
    # FinBERT Configuration
    FINBERT_ENABLED: bool = False  # Disabled - no news source implemented
    FINBERT_MODEL: str = "ProsusAI/finbert"
    FINBERT_DEVICE: str = "cpu"
    
    # Risk Configuration
    MAX_RISK_PER_TRADE: float = Field(default=20, ge=0, allow_inf_nan=False)  # INR
    DAILY_LOSS_LIMIT: float = Field(default=60, ge=0, allow_inf_nan=False)  # INR
    MAX_TRADES_PER_DAY: int = Field(default=2, ge=0, le=2)
    MAX_OPEN_POSITIONS: int = Field(default=1, ge=1, le=1)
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
        hide_input_in_errors=True,
        extra="ignore"
    )


settings = Settings()


def get_settings() -> Settings:
    return settings
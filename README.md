# AI Trading Research System
Indian Stock Market Short-Term Forecasting and Paper Trading System

## Overview
This is a research system for short-term forecasting and paper trading of Indian stocks (NSE) using:
- **Chronos-2** (Amazon) - Zero-shot time series forecasting
- **TimesFM 2.5** (Google) - Zero-shot time series forecasting  
- **FinBERT** - Financial sentiment analysis
- **Angel One SmartAPI** - Market data provider
- **Deterministic Risk Engine** - Hard risk rules with absolute authority

## Architecture
```
Angel One SmartAPI → Data Validation → Technical Features
                                          ↓
                    ┌───────────────────┼───────────────────┐
                    ▼                   ▼                   ▼
              Chronos-2           TimesFM 2.5           FinBERT
                    │                   │                   │
                    └───────────────────┼───────────────────┘
                                        ▼
                              Forecast Comparator
                                        ▼
                                  Signal Engine
                                        ▼
                              Risk Engine (ABSOLUTE)
                                        ▼
                              Paper Trading Engine
                                        ▼
                              CSV Logs + Console
```

## Features
- **Paper Trading Only** - No real orders placed
- **5-minute candles** (configurable: 1min, 5min, 15min)
- **Hard Risk Rules**: Max ₹20/trade, ₹60/day loss limit, 8 trades/day max
- **Force Exit at 15:15 IST** - All positions closed
- **CSV Trade Logging** - Complete audit trail
- **No Look-Ahead Bias** - Strict temporal validation
- **Model Failure = NO_TRADE** - Safe defaults

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Credentials
```bash
cp .env.example .env
# Edit .env with your Angel One credentials
```

### 3. Get Angel One Credentials
1. Register at https://smartapi.angelbroking.com/
2. Create an app to get API Key
3. Enable TOTP for 2FA: https://smartapi.angelbroking.com/enable-totp
4. Fill in `.env`:
   ```
   ANGEL_API_KEY=your_key
   ANGEL_CLIENT_ID=your_client_id
   ANGEL_PASSWORD=your_mpin
   ANGEL_TOTP_SECRET=your_totp_secret
   ```

### 4. Run
```bash
python run.py
```

## Configuration
Key settings in `.env`:
- `PAPER_TRADING=true` - **Always true for safety**
- `MAX_RISK_PER_TRADE=20` - Max ₹ risk per trade
- `DAILY_LOSS_LIMIT=60` - Max ₹ loss per day
- `MAX_TRADES_PER_DAY=8` - Max trades per day
- `INITIAL_CAPITAL=1000` - Simulated capital

## Output
- **Console**: Real-time status with forecasts, signals, risk status
- **CSV**: `data/trades.csv` - Complete trade history

## Trade Log Schema
```
timestamp, symbol, timeframe, side, quantity,
entry_price, exit_price, stop_loss, target_price,
exit_reason, chronos_forecast, timesfm_forecast,
forecast_agreement, finbert_sentiment,
system_confidence_score, pnl, pnl_percentage, trade_status
```

## Safety
- **PAPER_TRADING defaults to TRUE**
- Risk engine has absolute authority - no AI override
- Model failures default to NO_TRADE
- No look-ahead bias in backtesting or live mode
- All secrets via environment variables

## Disclaimer
**This is a RESEARCH SYSTEM for experimentation only.**
- Not financial advice
- Not a profitable trading strategy guarantee
- Past performance ≠ future results
- Paper trading results may not reflect real trading
- Use at your own risk

## Project Structure
```
ai_trading_system/
├── app/
│   ├── config.py           # Configuration (Pydantic Settings)
│   ├── broker/             # Angel One adapter
│   ├── data/               # Candles, validation, indicators
│   ├── forecasting/        # Chronos-2, TimesFM, Comparator
│   ├── sentiment/          # FinBERT
│   ├── strategy/           # Signal Engine
│   ├── risk/               # Deterministic Risk Engine
│   ├── trading/            # Paper Trader
│   └── utils/              # Time, Logging
├── data/
│   ├── historical/         # Historical data cache
│   └── trades.csv          # Trade logs
├── tests/                  # Unit tests
├── .env.example            # Config template
├── .gitignore
├── requirements.txt
└── run.py                  # Main entry point
```

## Testing
```bash
pytest tests/ -v
```

## License
MIT License - Research Use Only"# ai-trading-system-" 

#!/usr/bin/env python
"""AI Trading Research System - Main entry point"""
import sys
import time
import signal
from datetime import datetime

from app.config import get_settings
from app.utils.logger import setup_logger
from app.utils.time_utils import now_ist, is_market_hours, wait_until_next_candle, format_ist
from app.data.candles import CandleFetcher, create_candle_fetcher
from app.data.validation import CandleValidator, create_validator
from app.data.indicators import TechnicalIndicators, create_indicators
from app.forecasting.chronos_model import ChronosForecaster, create_chronos_forecaster
from app.forecasting.timesfm_model import TimesFMForecaster, create_timesfm_forecaster
from app.forecasting.comparator import ForecastComparator, create_comparator
from app.sentiment.finbert import FinBERTAnalyzer, create_finbert_analyzer
from app.strategy.signal_engine import SignalEngine, create_signal_engine
from app.risk.risk_engine import RiskEngine, create_risk_engine
from app.trading.paper_trader import PaperTrader, create_paper_trader
from app.broker.angelone import AngelOneAdapter

logger = setup_logger("main")


class TradingSystem:
    """Main trading system orchestrator"""
    
    def __init__(self):
        self.settings = get_settings()
        self.running = False
        
        # Initialize components
        self.broker = AngelOneAdapter()
        self.candle_fetcher = create_candle_fetcher(self.broker)
        self.validator = create_validator()
        self.indicators = create_indicators()
        self.chronos = create_chronos_forecaster()
        self.timesfm = create_timesfm_forecaster()
        self.comparator = create_comparator()
        self.finbert = create_finbert_analyzer() if self.settings.FINBERT_ENABLED else None
        self.signal_engine = create_signal_engine()
        self.risk_engine = create_risk_engine()
        self.paper_trader = create_paper_trader(self.risk_engine)
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._shutdown)
        signal.signal(signal.SIGTERM, self._shutdown)
    
    def _shutdown(self, signum, frame):
        logger.info("Shutdown signal received")
        self.running = False
    
    def initialize(self) -> bool:
        """Initialize all components"""
        logger.info("=" * 60)
        logger.info("AI TRADING RESEARCH SYSTEM - INITIALIZING")
        logger.info("=" * 60)
        logger.info(f"Mode: {'PAPER TRADING' if self.settings.PAPER_TRADING else 'LIVE'}")
        logger.info(f"Symbol: {self.settings.SYMBOL} ({self.settings.MARKET})")
        logger.info(f"Timeframe: {self.settings.TIMEFRAME}")
        logger.info(f"Capital: ₹{self.settings.INITIAL_CAPITAL:.2f}")
        
        # Authenticate broker
        logger.info("Authenticating with Angel One...")
        if not self.broker.authenticate():
            logger.error("Failed to authenticate with Angel One")
            return False
        
        # Load models
        logger.info("Loading Chronos-2 model...")
        if not self.chronos.load_model():
            logger.error("Failed to load Chronos-2")
            return False
        
        logger.info("Loading TimesFM model...")
        if not self.timesfm.load_model():
            logger.error("Failed to load TimesFM")
            return False
        
        if self.finbert:
            logger.info("Loading FinBERT model...")
            if not self.finbert.load_model():
                logger.warning("Failed to load FinBERT (continuing without sentiment)")
                self.finbert = None
        
        # Fetch initial historical data for context
        logger.info("Fetching initial historical data...")
        historical = self.candle_fetcher.fetch_historical(days_back=30)
        if not historical:
            logger.error("Failed to fetch historical data")
            return False
        
        # Validate
        val_result = self.validator.validate_sequence(historical)
        if not val_result:
            logger.error(f"Historical data validation failed: {val_result.errors}")
            return False
        if val_result.warnings:
            for w in val_result.warnings:
                logger.warning(f"Data warning: {w}")
        
        logger.info(f"Loaded {len(historical)} validated candles")
        logger.info("System initialized successfully")
        return True
    
    def run_cycle(self):
        """Run one trading cycle"""
        cycle_start = now_ist()
        logger.info(f"\n{'='*60}")
        logger.info(f"CYCLE START: {format_ist(cycle_start)}")
        logger.info(f"{'='*60}")
        
        # 1. Get latest completed candle
        candle = self.candle_fetcher.get_latest_completed_candle()
        if not candle:
            logger.warning("No completed candle available yet")
            return
        
        logger.info(f"Latest candle: {candle}")
        
        # 2. Get historical context for forecasting
        historical = self.candle_fetcher.fetch_historical(days_back=5)
        if len(historical) < 50:
            logger.warning(f"Insufficient history for forecasting: {len(historical)} candles")
            return
        
        # 3. Validate recent candles
        recent_candles = historical[-100:]  # Last 100 candles
        val_result = self.validator.validate_sequence(recent_candles)
        if not val_result:
            logger.error(f"Recent data validation failed: {val_result.errors}")
            return
        
        # 4. Calculate indicators
        df = self.candle_fetcher.get_candles_dataframe(historical)
        df_with_indicators = self.indicators.calculate_all(df)
        latest_indicators = self.indicators.get_latest_indicators(df_with_indicators)
        
        # 5. Prepare context for forecasting (close prices)
        close_prices = df["close"].values[-self.settings.CHRONOS_CONTEXT_LENGTH:]
        
        # 6. Generate forecasts
        logger.info("Generating Chronos-2 forecast...")
        chronos_fc = self.chronos.forecast(close_prices)
        
        logger.info("Generating TimesFM forecast...")
        timesfm_fc = self.timesfm.forecast(close_prices)
        
        # 7. Compare forecasts
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        
        # 8. Get sentiment (optional)
        news_text = None  # TODO: Implement news fetching
        finbert_result = None
        if self.finbert and news_text:
            finbert_result = self.finbert.analyze(news_text)
        
        # 9. Generate signal
        signal = self.signal_engine.generate_signal(
            chronos_fc, timesfm_fc, latest_indicators, news_text
        )
        
        # 10. Get current price for execution
        current_price = self.broker.get_ltp(
            self.settings.SYMBOL, self.settings.SYMBOL_TOKEN, self.settings.MARKET
        ) or candle.close
        
        # 11. Log status
        self._log_status(candle, current_price, latest_indicators, comparison, signal)
        
        # 12. Execute signal through risk engine and paper trader
        if signal.signal != "NO_TRADE":
            self.paper_trader.execute_signal(signal, current_price)
        
        # 13. Update existing positions
        self.paper_trader.update_positions(current_price, cycle_start)
        
        # 14. Check force exit
        if self.risk_engine.should_force_exit():
            logger.warning("Force exit time reached - closing all positions")
            self.paper_trader._force_close_all(current_price, cycle_start, "FORCE_EXIT_EOD")
            self.running = False
    
    def _log_status(self, candle, current_price, indicators, comparison, signal):
        """Log current status to console"""
        logger.info(f"\nTIME: {format_ist(now_ist())}")
        logger.info(f"MARKET: {self.settings.MARKET} | SYMBOL: {self.settings.SYMBOL} | TF: {self.settings.TIMEFRAME}")
        logger.info(f"PRICE: ₹{current_price:.2f} (Candle Close: ₹{candle.close:.2f})")
        
        if comparison.get("chronos_available"):
            c = comparison
            logger.info(f"CHRONOS-2: Dir={c.get('chronos_direction')} Conf={c.get('chronos_confidence', 0):.2f} "
                       f"Change={c.get('chronos_price_change_pct', 0):+.2f}%")
        
        if comparison.get("timesfm_available"):
            c = comparison
            logger.info(f"TIMESFM: Dir={c.get('timesfm_direction')} Conf={c.get('timesfm_confidence', 0):.2f} "
                       f"Change={c.get('timesfm_price_change_pct', 0):+.2f}%")
        
        logger.info(f"FORECAST AGREEMENT: {comparison.get('forecast_agreement', 'N/A')} "
                   f"(Dir Match: {comparison.get('direction_agreement', False)})")
        
        logger.info(f"RSI: {indicators.get('rsi', 'N/A'):.1f} | "
                   f"EMA20: ₹{indicators.get('ema_20', 'N/A'):.2f} | "
                   f"EMA50: ₹{indicators.get('ema_50', 'N/A'):.2f} | "
                   f"VWAP: ₹{indicators.get('vwap', 'N/A'):.2f} | "
                   f"ATR: ₹{indicators.get('atr', 'N/A'):.2f}")
        
        if signal.finbert_result:
            f = signal.finbert_result
            logger.info(f"FINBERT: {f.get('sentiment', 'N/A')} "
                       f"(Score: {f.get('sentiment_score', 0):+.2f} Conf: {f.get('confidence', 0):.2f})")
        
        logger.info(f"SIGNAL: {signal.signal}")
        logger.info(f"RISK CHECK: {'APPROVED' if signal.signal != 'NO_TRADE' else 'SKIPPED'}")
        logger.info(f"FINAL ACTION: {signal.signal}")
        logger.info(f"REASON: {signal.reason}")
        logger.info(f"SYSTEM CONFIDENCE: {signal.system_confidence_score:.2f}")
        
        risk_status = self.risk_engine.get_status()
        logger.info(f"RISK STATUS: Daily P&L: ₹{risk_status['daily_pnl']:.2f} | "
                   f"Trades: {risk_status['trades_today']}/{risk_status['max_trades_per_day']} | "
                   f"Open: {risk_status['open_positions']}/{risk_status['max_open_positions']}")
        
        portfolio_val = self.paper_trader.get_portfolio_value(current_price)
        logger.info(f"PORTFOLIO: ₹{portfolio_val:.2f} (Base: ₹{self.settings.INITIAL_CAPITAL:.2f})")
    
    def run(self):
        """Main trading loop"""
        if not self.initialize():
            logger.error("Initialization failed")
            return
        
        self.running = True
        logger.info("Starting trading loop...")
        
        while self.running:
            try:
                if not is_market_hours(self.settings):
                    logger.info("Market closed. Waiting for market hours...")
                    time.sleep(60)
                    continue
                
                self.run_cycle()
                
                # Wait for next candle
                wait_until_next_candle(5)  # 5-minute candles
                
            except KeyboardInterrupt:
                logger.info("Interrupted by user")
                break
            except Exception as e:
                logger.error(f"Error in trading loop: {e}", exc_info=True)
                time.sleep(10)  # Brief pause before retry
        
        # Cleanup
        self.shutdown()
    
    def shutdown(self):
        """Graceful shutdown"""
        logger.info("Shutting down...")
        self.running = False
        
        # Close any remaining positions at last known price
        # (In paper trading, we just log)
        
        self.broker.close()
        
        # Print final summary
        risk_status = self.risk_engine.get_status()
        logger.info(f"\n{'='*60}")
        logger.info("SESSION SUMMARY")
        logger.info(f"{'='*60}")
        logger.info(f"Total Trades: {risk_status['trades_today']}")
        logger.info(f"Daily P&L: ₹{risk_status['daily_pnl']:.2f}")
        logger.info(f"Final Portfolio: ₹{self.paper_trader.get_portfolio_value(0):.2f}")
        logger.info(f"Trade Log: {self.settings.TRADES_CSV}")
        logger.info("System stopped")


def main():
    """Entry point"""
    print("""
╔═══════════════════════════════════════════════════════════════╗
║     AI TRADING RESEARCH SYSTEM - INDIAN STOCK MARKET          ║
║     Chronos-2 + TimesFM + FinBERT + Paper Trading             ║
║     NSE | RELIANCE | 5-min | ₹500-₹1000 Capital               ║
╚═══════════════════════════════════════════════════════════════╝
    """)
    
    system = TradingSystem()
    system.run()


if __name__ == "__main__":
    main()
"""Historical backtesting engine"""
import logging
from datetime import datetime, timedelta
from typing import List, Optional, Literal
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import numpy as np
import pytz

from app.config import get_settings, Settings
from app.data.candles import CandleFetcher
from app.data.validation import CandleValidator, create_validator
from app.data.indicators import TechnicalIndicators, create_indicators
from app.forecasting.chronos_model import ChronosForecaster, create_chronos_forecaster
from app.forecasting.timesfm_model import TimesFMForecaster, create_timesfm_forecaster
from app.forecasting.comparator import ForecastComparator, create_comparator
from app.strategy.signal_engine import SignalEngine, create_signal_engine
from app.risk.risk_engine import RiskEngine, TradeProposal, create_risk_engine
from app.trading.paper_trader import PaperTrader, PaperPosition
from app.utils.time_utils import IST, get_candle_boundaries
from app.backtesting.data_loader import HistoricalDataLoader, create_data_loader
from app.backtesting.metrics import calculate_metrics, BacktestConfig
from app.backtesting.result import (
    BacktestTrade, BacktestResult, BacktestMetrics, BacktestConfig,
    create_backtest_result
)

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Historical backtesting engine using production components"""
    
    STRATEGY_MODES = [
        "CHRONOS_ONLY",
        "TIMESFM_ONLY", 
        "CHRONOS_TIMESFM",
        "CHRONOS_TIMESFM_TECHNICAL",
        "CHRONOS_TIMESFM_FINBERT"
    ]
    
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        
        # Production components (reused)
        self.chronos = create_chronos_forecaster()
        self.timesfm = create_timesfm_forecaster()
        self.comparator = create_comparator()
        self.indicators = create_indicators()
        self.validator = create_validator()
        self.signal_engine = create_signal_engine()
        self.risk_engine = create_risk_engine(self.settings)
        
        # Transaction cost config
        self.brokerage = self.settings.BROKERAGE if hasattr(self.settings, 'BROKERAGE') else 0.0
        self.stt = self.settings.STT if hasattr(self.settings, 'STT') else 0.0
        self.exchange_charges = self.settings.EXCHANGE_CHARGES if hasattr(self.settings, 'EXCHANGE_CHARGES') else 0.0
        self.gst = self.settings.GST if hasattr(self.settings, 'GST') else 0.0
        self.stamp_duty = self.settings.STAMP_DUTY if hasattr(self.settings, 'STAMP_DUTY') else 0.0
        self.slippage_percent = self.settings.SLIPPAGE_PERCENT if hasattr(self.settings, 'SLIPPAGE_PERCENT') else 0.0
        
        # State
        self.trades: List[BacktestTrade] = []
        self.equity_curve: List[dict] = []
        self.rejected_signals = 0
        self.current_positions: dict = {}
        self.current_capital = self.settings.INITIAL_CAPITAL
        self.peak_capital = self.settings.INITIAL_CAPITAL
        
        # Strategy mode
        self.strategy_mode = "CHRONOS_TIMESFM"  # Default
    
    def configure_costs(
        self,
        brokerage: float = 0.0,
        stt: float = 0.0,
        exchange_charges: float = 0.0,
        gst: float = 0.0,
        stamp_duty: float = 0.0,
        slippage_percent: float = 0.0
    ):
        """Configure transaction costs"""
        self.brokerage = brokerage
        self.stt = stt
        self.exchange_charges = exchange_charges
        self.gst = gst
        self.stamp_duty = stamp_duty
        self.slippage_percent = slippage_percent
    
    def set_strategy_mode(self, mode: str):
        """Set backtest strategy mode"""
        if mode not in self.STRATEGY_MODES:
            raise ValueError(f"Invalid mode: {mode}. Must be one of {self.STRATEGY_MODES}")
        self.strategy_mode = mode
    
    def run(self, df: pd.DataFrame) -> BacktestResult:
        """
        Run backtest on historical data
        
        Args:
            df: DataFrame with OHLCV data, datetime index (IST)
            
        Returns:
            BacktestResult with trades, metrics, equity curve
        """
        logger.info(f"Starting backtest with {len(df)} candles, mode={self.strategy_mode}")
        
        # Validate data
        val_result = self.validator.validate_dataframe(df)
        if not val_result:
            raise ValueError(f"Data validation failed: {val_result.errors}")
        
        # Filter to market hours
        df = self._filter_market_hours(df)
        
        # Initialize components
        self._reset_state()
        
        # Process each completed candle
        for i in range(50, len(df)):  # Need min history for indicators/forecasting
            candle_time = df.index[i]
            current_candle = df.iloc[i]
            
            # Historical data up to current candle (inclusive)
            history_df = df.iloc[:i+1]
            
            # Process this candle
            self._process_candle(history_df, current_candle, candle_time)
            
            # Record equity
            self._record_equity(candle_time)
        
        # Force close any remaining positions at end
        if self.current_positions:
            last_price = float(df["close"].iloc[-1])
            last_time = df.index[-1]
            self._force_close_all(last_price, last_time, "END_OF_DATA")
        
        # Calculate metrics
        metrics = calculate_metrics(self.trades, self._build_config(), self.equity_curve)
        metrics.rejected_signals = self.rejected_signals
        
        logger.info(f"Backtest complete: {len(self.trades)} trades, Net P&L: ₹{metrics.net_pnl:.2f}")
        
        return create_backtest_result(
            config=self._build_config(),
            trades=self.trades,
            metrics=metrics,
            equity_curve=self.equity_curve
        )
    
    def _reset_state(self):
        """Reset backtest state"""
        self.trades = []
        self.equity_curve = []
        self.rejected_signals = 0
        self.current_positions = {}
        self.current_capital = self.settings.INITIAL_CAPITAL
        self.peak_capital = self.settings.INITIAL_CAPITAL
        self.risk_engine.daily_pnl = 0.0
        self.risk_engine.trades_today = 0
        self.risk_engine.open_positions = 0
        self.risk_engine.last_reset_date = datetime.now().date()
    
    def _filter_market_hours(self, df: pd.DataFrame) -> pd.DataFrame:
        """Keep only market hours candles"""
        market_open = pd.Timestamp("09:15").time()
        market_close = pd.Timestamp("15:15").time()
        
        mask = (df.index.time >= market_open) & (df.index.time <= market_close)
        return df[mask]
    
    def _process_candle(self, history_df: pd.DataFrame, current_candle: pd.Series, candle_time: datetime):
        """Process a single completed candle"""
        current_price = float(current_candle["close"])
        current_candle_index = len(history_df) - 1
        
        # Calculate indicators on history up to current candle
        df_with_indicators = self.indicators.calculate_all(history_df)
        latest_indicators = self.indicators.get_latest_indicators(df_with_indicators)
        
        # Get forecasts based on strategy mode (sequential)
        chronos_fc, timesfm_fc = self._get_forecasts(
            history_df["close"].values, 
            self.strategy_mode
        )
        
        # Compare forecasts
        comparison = self.comparator.compare(chronos_fc, timesfm_fc)
        
        # Generate signal
        signal = self.signal_engine.generate_signal(chronos_fc, timesfm_fc, latest_indicators)
        
        # Check if we should process signals (risk check)
        if signal.signal != "NO_TRADE":
            # Create proposal
            atr = latest_indicators.get("atr", current_price * 0.01)
            if atr <= 0:
                atr = current_price * 0.01
            
            if signal.signal == "LONG":
                stop_loss = current_price - (atr * 1.5)
                target = current_price + (atr * 3.0)
            else:
                stop_loss = current_price + (atr * 1.5)
                target = current_price - (atr * 3.0)
            
            proposal = TradeProposal(
                symbol=self.settings.SYMBOL,
                side=signal.signal,
                entry_price=current_price,
                stop_loss=round(stop_loss, 2),
                target_price=round(target, 2),
                quantity=100,
                confidence=signal.system_confidence_score
            )
            
            # Risk check
            risk_result = self.risk_engine.validate_proposal(proposal)
            
            if risk_result.approved:
                # Execute trade with slippage
                entry_price = self._apply_slippage(current_price, signal.signal)
                
                position = PaperPosition(
                    symbol=self.settings.SYMBOL,
                    side=signal.signal,
                    quantity=risk_result.adjusted_quantity,
                    entry_price=entry_price,
                    stop_loss=round(stop_loss, 2),
                    target_price=proposal.target_price,
                    entry_time=candle_time,
                    entry_candle_index=current_candle_index,
                    trade_id=f"BT{len(self.trades):04d}",
                    chronos_forecast=chronos_fc,
                    timesfm_forecast=timesfm_fc,
                    forecast_comparison=comparison,
                    finbert_result=None,
                    system_confidence_score=signal.system_confidence_score,
                    technical_indicators=latest_indicators
                )
                
                self.current_positions[position.trade_id] = position
                self.risk_engine.record_trade_open()
            else:
                self.rejected_signals += 1
        
        # Update existing positions
        self._update_positions(current_price, current_candle, candle_time, current_candle_index)
        
        # Check force exit
        if self._is_force_exit_time(candle_time):
            self._force_close_all(current_price, candle_time, "FORCE_EXIT_EOD")
    
    def _get_forecasts(self, close_prices: np.ndarray, mode: str) -> tuple:
        """Get forecasts based on strategy mode (sequential - for backward compat)"""
        chronos_fc = None
        timesfm_fc = None
        
        context = close_prices[-self.settings.CHRONOS_CONTEXT_LENGTH:]
        
        if mode in ["CHRONOS_ONLY", "CHRONOS_TIMESFM", "CHRONOS_TIMESFM_TECHNICAL", "CHRONOS_TIMESFM_FINBERT"]:
            chronos_fc = self.chronos.forecast(context)
        
        if mode in ["TIMESFM_ONLY", "CHRONOS_TIMESFM", "CHRONOS_TIMESFM_TECHNICAL", "CHRONOS_TIMESFM_FINBERT"]:
            timesfm_fc = self.timesfm.forecast(context)
        
        return chronos_fc, timesfm_fc
    
    def _get_forecasts_batch(
        self, 
        all_contexts: List[np.ndarray], 
        mode: str
    ) -> List[tuple]:
        """
        Get forecasts for multiple contexts using sequential inference for accuracy
        (Batch inference produces different results due to numerical differences in transformer models)
        
        Returns:
            List of (chronos_fc, timesfm_fc) tuples
        """
        results = []
        for context in all_contexts:
            chronos_fc = None
            timesfm_fc = None
            
            if mode in ["CHRONOS_ONLY", "CHRONOS_TIMESFM", "CHRONOS_TIMESFM_TECHNICAL", "CHRONOS_TIMESFM_FINBERT"]:
                chronos_fc = self.chronos.forecast(context)
            
            if mode in ["TIMESFM_ONLY", "CHRONOS_TIMESFM", "CHRONOS_TIMESFM_TECHNICAL", "CHRONOS_TIMESFM_FINBERT"]:
                timesfm_fc = self.timesfm.forecast(context)
            
            results.append((chronos_fc, timesfm_fc))
        
        return results
    
    def _apply_slippage(self, price: float, side: str) -> float:
        """Apply slippage to execution price"""
        if self.slippage_percent == 0:
            return price
        slip = price * (self.slippage_percent / 100)
        return price + slip if side == "LONG" else price - slip
    
    def _calculate_costs(self, price: float, quantity: int, side: str) -> float:
        """Calculate transaction costs for a trade"""
        turnover = price * quantity
        
        costs = 0.0
        costs += turnover * (self.brokerage / 100)  # Brokerage %
        costs += turnover * (self.stt / 100)  # STT %
        costs += turnover * (self.exchange_charges / 100)  # Exchange %
        costs += costs * (self.gst / 100)  # GST on brokerage+exchange
        costs += turnover * (self.stamp_duty / 100)  # Stamp duty %
        
        return costs
    
    def _update_positions(self, current_price: float, current_candle: pd.Series, candle_time: datetime, current_candle_index: int):
        """Check and close positions based on SL/target/force exit/timeout"""
        to_close = []
        
        for trade_id, pos in self.current_positions.items():
            exit_reason = None
            exit_price = current_price
            
            # Check holding period timeout
            max_holding = self.settings.MAX_HOLDING_CANDLES
            candles_held = current_candle_index - pos.entry_candle_index
            if candles_held >= max_holding:
                exit_reason = "TIMEOUT"
                exit_price = current_price
            
            # Check if stop loss or target hit within this candle
            # Conservative: if both SL and target hit in same candle, assume SL first
            high = float(current_candle["high"])
            low = float(current_candle["low"])
            
            if pos.side == "LONG":
                sl_hit = low <= pos.stop_loss
                target_hit = high >= pos.target_price if pos.target_price else False
                
                if sl_hit and target_hit:
                    # Both hit - conservative: assume stop loss first
                    exit_reason = "STOP_LOSS"
                    exit_price = pos.stop_loss
                elif sl_hit:
                    exit_reason = "STOP_LOSS"
                    exit_price = pos.stop_loss
                elif target_hit:
                    exit_reason = "TARGET_HIT"
                    exit_price = pos.target_price
            
            elif pos.side == "SHORT":
                sl_hit = high >= pos.stop_loss
                target_hit = low <= pos.target_price if pos.target_price else False
                
                if sl_hit and target_hit:
                    exit_reason = "STOP_LOSS"
                    exit_price = pos.stop_loss
                elif sl_hit:
                    exit_reason = "STOP_LOSS"
                    exit_price = pos.stop_loss
                elif target_hit:
                    exit_reason = "TARGET_HIT"
                    exit_price = pos.target_price
            
            if exit_reason:
                to_close.append((trade_id, exit_reason, exit_price))
        
        for trade_id, reason, price in to_close:
            self._close_position(trade_id, reason, price, candle_time)
    
    def _close_position(self, trade_id: str, reason: str, exit_price: float, exit_time: datetime):
        """Close a position and record trade"""
        pos = self.current_positions.pop(trade_id)
        
        # Calculate P&L
        if pos.side == "LONG":
            gross_pnl = (exit_price - pos.entry_price) * pos.quantity
        else:
            gross_pnl = (pos.entry_price - exit_price) * pos.quantity
        
        # Transaction costs
        entry_costs = self._calculate_costs(pos.entry_price, pos.quantity, pos.side)
        exit_costs = self._calculate_costs(exit_price, pos.quantity, pos.side)
        total_costs = entry_costs + exit_costs
        
        net_pnl = gross_pnl - total_costs
        pnl_pct = (net_pnl / (pos.entry_price * pos.quantity)) * 100
        
        # Record in risk engine
        self.risk_engine.record_trade_close(net_pnl)
        
        # Holding time
        holding_minutes = int((exit_time - pos.entry_time).total_seconds() / 60)
        
        # Create trade record
        trade = BacktestTrade(
            entry_timestamp=pos.entry_time.isoformat(),
            exit_timestamp=exit_time.isoformat(),
            symbol=pos.symbol,
            timeframe=self.settings.TIMEFRAME,
            side=pos.side,
            quantity=pos.quantity,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            stop_loss=pos.stop_loss,
            target_price=pos.target_price,
            exit_reason=reason,
            pnl=round(net_pnl, 2),
            pnl_percentage=round(pnl_pct, 2),
            holding_minutes=holding_minutes,
            chronos_forecast=pos.chronos_forecast,
            timesfm_forecast=pos.timesfm_forecast,
            forecast_agreement=pos.forecast_comparison.get("forecast_agreement", "N/A") if pos.forecast_comparison else "N/A",
            system_confidence_score=pos.system_confidence_score,
            transaction_costs=round(total_costs, 2),
            slippage=self.slippage_percent
        )
        
        self.trades.append(trade)
        
        logger.info(f"BACKTEST TRADE: {pos.side} {pos.quantity} {pos.symbol} @ {exit_price:.2f} "
                   f"P&L: ₹{net_pnl:.2f} ({pnl_pct:.2f}%) Reason: {reason}")
    
    def _force_close_all(self, current_price: float, current_time: datetime, reason: str):
        """Force close all open positions"""
        trade_ids = list(self.current_positions.keys())
        for trade_id in trade_ids:
            self._close_position(trade_id, reason, current_price, current_time)
        logger.warning(f"FORCE CLOSED ALL POSITIONS: {reason}")
    
    def _is_force_exit_time(self, candle_time: datetime) -> bool:
        """Check if it's force exit time (15:15 IST)"""
        try:
            exit_hour, exit_min = map(int, self.settings.FORCE_EXIT_TIME.split(":"))
            return candle_time.hour >= exit_hour and candle_time.minute >= exit_min
        except Exception:
            return False
    
    def _record_equity(self, timestamp: datetime):
        """Record current equity for drawdown tracking"""
        unrealized_pnl = 0.0
        # For simplicity, use last close price for all positions
        # In reality, would use current market price
        
        equity = self.current_capital + self.risk_engine.daily_pnl + unrealized_pnl
        self.peak_capital = max(self.peak_capital, equity)
        drawdown = self.peak_capital - equity
        drawdown_pct = (drawdown / self.peak_capital * 100) if self.peak_capital > 0 else 0
        
        self.equity_curve.append({
            "timestamp": timestamp.isoformat(),
            "equity": round(equity, 2),
            "drawdown": round(drawdown, 2),
            "drawdown_pct": round(drawdown_pct, 2)
        })
    
    def _build_config(self) -> BacktestConfig:
        return BacktestConfig(
            symbol=self.settings.SYMBOL,
            timeframe=self.settings.TIMEFRAME,
            period_start=self.equity_curve[0]["timestamp"] if self.equity_curve else "",
            period_end=self.equity_curve[-1]["timestamp"] if self.equity_curve else "",
            initial_capital=self.settings.INITIAL_CAPITAL,
            max_risk_per_trade=self.settings.MAX_RISK_PER_TRADE,
            daily_loss_limit=self.settings.DAILY_LOSS_LIMIT,
            max_trades_per_day=self.settings.MAX_TRADES_PER_DAY,
            max_open_positions=self.settings.MAX_OPEN_POSITIONS,
            force_exit_time=self.settings.FORCE_EXIT_TIME,
            strategy_mode=self.strategy_mode,
            brokerage=self.brokerage,
            stt=self.stt,
            exchange_charges=self.exchange_charges,
            gst=self.gst,
            stamp_duty=self.stamp_duty,
            slippage_percent=self.slippage_percent,
            chronos_model=self.settings.CHRONOS_MODEL,
            timesfm_model=self.settings.TIMESFM_MODEL,
            finbert_enabled=self.settings.FINBERT_ENABLED
        )


def create_backtest_engine(settings: Optional[Settings] = None) -> BacktestEngine:
    return BacktestEngine(settings)
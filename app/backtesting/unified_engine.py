"""Unified backtesting engine with single-pass shared inference"""
import logging
from datetime import datetime
from typing import List, Optional, Dict, Literal, Tuple
from dataclasses import dataclass, field
from copy import deepcopy

import pandas as pd
import numpy as np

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
from app.backtesting.data_loader import HistoricalDataLoader, create_data_loader
from app.backtesting.metrics import calculate_metrics, BacktestConfig
from app.backtesting.result import (
    BacktestTrade, BacktestResult, BacktestMetrics, BacktestConfig,
    create_backtest_result
)

logger = logging.getLogger(__name__)


@dataclass
class ExperimentState:
    """Independent trading state for one experiment"""
    risk_engine: RiskEngine
    paper_trader: PaperTrader
    signal_engine: SignalEngine
    trades: list = field(default_factory=list)
    equity_curve: list = field(default_factory=list)
    rejected_signals: int = 0
    current_positions: dict = field(default_factory=dict)
    current_capital: float = 0.0
    peak_capital: float = 0.0
    trades: list = field(default_factory=list)
    equity_curve: list = field(default_factory=list)
    rejected_signals: int = 0
    current_positions: dict = field(default_factory=dict)
    current_capital: float = 0.0
    peak_capital: float = 0.0
    daily_pnl: float = 0.0
    trades_today: int = 0
    open_positions: int = 0
    last_reset_date: datetime = field(default_factory=lambda: datetime.now().date())


@dataclass
class SharedForecast:
    """Shared forecast results for all experiments at one decision point"""
    chronos_forecast: Optional[dict] = None
    timesfm_forecast: Optional[dict] = None
    comparison: Optional[dict] = None
    technical_indicators: dict = field(default_factory=dict)


class UnifiedBacktestEngine:
    """
    Unified backtesting engine with single-pass shared inference.
    
    Computes forecasts once per decision point and shares across all experiments.
    Maintains 4 independent trading states for the 4 experiment modes.
    """
    
    STRATEGY_MODES = [
        "CHRONOS_ONLY",
        "TIMESFM_ONLY", 
        "CHRONOS_TIMESFM",
        "CHRONOS_TIMESFM_TECHNICAL",
        "CHRONOS_TIMESFM_FINBERT"
    ]
    
    # Map experiment names to the models they use
    EXPERIMENT_CONFIG = {
        "Chronos-2 Only": {
            "mode": "CHRONOS_ONLY",
            "use_chronos": True,
            "use_timesfm": False,
            "use_technical": False,
        },
        "TimesFM 2.5 Only": {
            "mode": "TIMESFM_ONLY",
            "use_chronos": False,
            "use_timesfm": True,
            "use_technical": False,
        },
        "Chronos-2 + TimesFM Agreement": {
            "mode": "CHRONOS_TIMESFM",
            "use_chronos": True,
            "use_timesfm": True,
            "use_technical": False,
        },
        "Chronos-2 + TimesFM + Technical": {
            "mode": "CHRONOS_TIMESFM_TECHNICAL",
            "use_chronos": True,
            "use_timesfm": True,
            "use_technical": True,
        },
    }
    
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        
        # Load models ONCE
        logger.info("Loading Chronos-2 model...")
        self.chronos = create_chronos_forecaster()
        self.chronos.load_model()
        
        logger.info("Loading TimesFM model...")
        self.timesfm = create_timesfm_forecaster()
        self.timesfm.load_model()
        
        # Shared components
        self.comparator = create_comparator()
        self.indicators = create_indicators()
        self.validator = create_validator()
        self.signal_engine = create_signal_engine()
        
        # Create 4 independent experiment states
        self.experiment_states: Dict[str, ExperimentState] = {}
        for name, config in self.EXPERIMENT_CONFIG.items():
            risk_engine = create_risk_engine()
            signal_engine = create_signal_engine()
            paper_trader = create_paper_trader(risk_engine)
            
            self.experiment_states[name] = ExperimentState(
                risk_engine=risk_engine,
                paper_trader=paper_trader,
                signal_engine=signal_engine,
                current_capital=self.settings.INITIAL_CAPITAL,
                peak_capital=self.settings.INITIAL_CAPITAL,
            )
        
        # Transaction cost config
        self.brokerage = self.settings.BROKERAGE if hasattr(self.settings, 'BROKERAGE') else 0.0
        self.stt = self.settings.STT if hasattr(self.settings, 'STT') else 0.0
        self.exchange_charges = self.settings.EXCHANGE_CHARGES if hasattr(self.settings, 'EXCHANGE_CHARGES') else 0.0
        self.gst = self.settings.GST if hasattr(self.settings, 'GST') else 0.0
        self.stamp_duty = self.settings.STAMP_DUTY if hasattr(self.settings, 'STAMP_DUTY') else 0.0
        self.slippage_percent = self.settings.SLIPPAGE_PERCENT if hasattr(self.settings, 'SLIPPAGE_PERCENT') else 0.0
        
        # Data validation
        self.validator = create_validator()
        
        # Transaction cost config
        self.brokerage = self.settings.BROKERAGE if hasattr(self.settings, 'BROKERAGE') else 0.0
        self.stt = self.settings.STT if hasattr(self.settings, 'STT') else 0.0
        self.exchange_charges = self.settings.EXCHANGE_CHARGES if hasattr(self.settings, 'EXCHANGE_CHARGES') else 0.0
        self.gst = self.settings.GST if hasattr(self.settings, 'GST') else 0.0
        self.stamp_duty = self.settings.STAMP_DUTY if hasattr(self.settings, 'STAMP_DUTY') else 0.0
        self.slippage_percent = self.settings.SLIPPAGE_PERCENT if hasattr(self.settings, 'SLIPPAGE_PERCENT') else 0.0
        
    def configure_costs(self, **costs):
        """Configure transaction costs"""
        self.brokerage = costs.get("brokerage", self.brokerage)
        self.stt = costs.get("stt", self.stt)
        self.exchange_charges = costs.get("exchange_charges", self.exchange_charges)
        self.gst = costs.get("gst", self.gst)
        self.stamp_duty = costs.get("stamp_duty", self.stamp_duty)
        self.slippage_percent = costs.get("slippage_percent", self.slippage_percent)
    
    def run(self, df: pd.DataFrame) -> Dict[str, BacktestResult]:
        """
        Run unified backtest with shared inference.
        
        Returns dict of experiment_name -> BacktestResult
        """
        logger.info(f"Starting unified backtest with {len(df)} candles")
        
        # Validate data
        val_result = self.validator.validate_dataframe(df)
        if not val_result:
            raise ValueError(f"Data validation failed: {val_result.errors}")
        
        # Filter to market hours
        df = self._filter_market_hours(df)
        
        # Reset all experiment states
        for state in self.experiment_states.values():
            self._reset_experiment_state(state)
        
        # Process each completed candle ONCE
        logger.info(f"Starting unified backtest with {len(df)} candles")
        
        for i in range(50, len(df)):  # Need min history for indicators/forecasting
            candle_time = df.index[i]
            current_candle = df.iloc[i]
            
            # Historical data up to current candle (inclusive)
            history_df = df.iloc[:i+1]
            
            # Process this candle for all experiments
            self._process_candle_unified(history_df, current_candle, candle_time)
            
            # Record equity for all experiments
            self._record_all_equity(candle_time)
        
        # Force close any remaining positions at end
        if any(state.current_positions for state in self.experiment_states.values()):
            last_price = float(df["close"].iloc[-1])
            last_time = df.index[-1]
            for name, state in self.experiment_states.items():
                if state.current_positions:
                    self._force_close_all(state, last_price, last_time, "END_OF_DATA")
        
        # Calculate metrics for each experiment
        results = {}
        for name, state in self.experiment_states.items():
            metrics = calculate_metrics(state.trades, self._build_config(name), state.equity_curve)
            metrics.rejected_signals = state.rejected_signals
            
            logger.info(f"{name}: {len(state.trades)} trades, Net P&L: ₹{metrics.net_pnl:.2f}")
            
            results[name] = create_backtest_result(
                config=self._build_config(name),
                trades=state.trades,
                metrics=metrics,
                equity_curve=state.equity_curve
            )
        
        return results
    
    def _process_candle_unified(self, history_df: pd.DataFrame, current_candle: pd.Series, candle_time: datetime):
        """Process a single candle for all experiments with shared forecasts"""
        current_price = float(current_candle["close"])
        current_candle_index = len(history_df) - 1
        
        # Calculate indicators ONCE on history up to current candle
        df_with_indicators = self.indicators.calculate_all(history_df)
        latest_indicators = self.indicators.get_latest_indicators(df_with_indicators)
        
        # Get forecasts ONCE (shared across all experiments)
        chronos_fc, timesfm_fc = self._get_shared_forecasts(history_df["close"].values)
        
        # Compare forecasts
        comparison = self.comparator.compare(
            chronos_fc if self.EXPERIMENT_CONFIG["Chronos-2 Only"]["use_chronos"] else None,
            timesfm_fc if self.EXPERIMENT_CONFIG["TimesFM 2.5 Only"]["use_timesfm"] else None
        )
        
        shared_forecast = SharedForecast(
            chronos_forecast=chronos_fc,
            timesfm_forecast=timesfm_fc,
            comparison=comparison,
            technical_indicators=latest_indicators
        )
        
        # Process for each experiment
        for name, config in self.EXPERIMENT_CONFIG.items():
            state = self.experiment_states[name]
            
            # Use appropriate forecasts based on experiment config
            chronos_fc = shared_forecast.chronos_forecast if config["use_chronos"] else None
            timesfm_fc = shared_forecast.timesfm_forecast if config["use_timesfm"] else None
            
            # Compare forecasts for this experiment
            comparison = self.comparator.compare(chronos_fc, timesfm_fc)
            
            # Generate signal for this experiment
            signal = state.signal_engine.generate_signal(
                chronos_fc, timesfm_fc, latest_indicators, None
            )
            
            # Check if we should process signals (risk check)
            if signal.signal != "NO_TRADE":
                self._execute_signal_for_experiment(name, state, signal, current_price, 
                                                   latest_indicators, chronos_fc, timesfm_fc, 
                                                   comparison, candle_time)
            else:
                state.rejected_signals += 1
        
        # Update existing positions for all experiments
        for state in self.experiment_states.values():
            self._update_positions(state, current_price, current_candle, candle_time, current_candle_index)
        
        # Check force exit for all
        if self._is_force_exit_time(candle_time):
            for state in self.experiment_states.values():
                self._force_close_all(state, current_price, candle_time, "FORCE_EXIT_EOD")
    
    def _get_shared_forecasts(self, close_prices: np.ndarray) -> Tuple[Optional[dict], Optional[dict]]:
        """Get forecasts from both models (single call per model per decision point)"""
        context = close_prices[-self.settings.CHRONOS_CONTEXT_LENGTH:]
        
        chronos_fc = self.chronos.forecast(context)
        timesfm_fc = self.timesfm.forecast(context)
        
        return chronos_fc, timesfm_fc
    
    def _execute_signal_for_experiment(self, name: str, state: ExperimentState, signal, 
                                       current_price: float, indicators: dict,
                                       chronos_fc: Optional[dict], timesfm_fc: Optional[dict],
                                       comparison: dict, candle_time: datetime):
        """Execute a trading signal for a specific experiment"""
        atr = indicators.get("atr", current_price * 0.01)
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
        risk_result = state.risk_engine.validate_proposal(proposal)
        
        if risk_result.approved:
            # Execute trade with slippage
            entry_price = self._apply_slippage(current_price, signal.signal)
            
            position = PaperPosition(
                symbol=self.settings.SYMBOL,
                side=signal.signal,
                quantity=risk_result.adjusted_quantity,
                entry_price=current_price,
                stop_loss=round(stop_loss, 2),
                target_price=proposal.target_price,
                entry_time=datetime.now(),
                entry_candle_index=0,  # Will be set correctly
                trade_id=f"BT{len(self.experiment_states[name].trades):04d}",
                chronos_forecast=chronos_fc,
                timesfm_forecast=timesfm_fc,
                forecast_comparison=comparison,
                finbert_result=None,
                system_confidence_score=signal.system_confidence_score,
                technical_indicators=indicators
            )
            
            self.experiment_states[name].current_positions[position.trade_id] = position
            state.risk_engine.record_trade_open()
        else:
            self.experiment_states[name].rejected_signals += 1
    
    def _update_positions(self, state: ExperimentState, current_price: float, 
                          current_candle: pd.Series, candle_time: datetime, 
                          current_candle_index: int):
        """Check and close positions based on SL/target/force exit/timeout"""
        to_close = []
        
        for trade_id, pos in state.current_positions.items():
            exit_reason = None
            exit_price = current_price
            
            # Check holding period timeout
            max_holding = self.settings.MAX_HOLDING_CANDLES
            candles_held = current_candle_index - pos.entry_candle_index
            if candles_held >= max_holding:
                exit_reason = "TIMEOUT"
                exit_price = current_price
            
            # Check if stop loss or target hit within this candle
            high = float(current_candle["high"])
            low = float(current_candle["low"])
            
            if pos.side == "LONG":
                sl_hit = low <= pos.stop_loss
                target_hit = high >= pos.target_price if pos.target_price else False
                
                if sl_hit and target_hit:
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
            self._close_position(state, trade_id, reason, price, candle_time)
    
    def _close_position(self, state: ExperimentState, trade_id: str, reason: str, 
                        exit_price: float, exit_time: datetime):
        """Close a position and record trade"""
        pos = state.current_positions.pop(trade_id)
        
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
        state.risk_engine.record_trade_close(net_pnl)
        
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
        
        self.experiment_states[name].trades.append(trade)
        
        logger.info(f"BACKTEST TRADE: {pos.side} {pos.quantity} {pos.symbol} @ {exit_price:.2f} "
                   f"P&L: ₹{net_pnl:.2f} ({pnl_pct:.2f}%) Reason: {reason}")
    
    def _force_close_all(self, state: ExperimentState, current_price: float, 
                         current_time: datetime, reason: str):
        """Force close all open positions"""
        trade_ids = list(state.current_positions.keys())
        for trade_id in trade_ids:
            self._close_position(state, trade_id, reason, current_price, current_time)
        logger.warning(f"FORCE CLOSED ALL POSITIONS: {reason}")
    
    def _is_force_exit_time(self, candle_time: datetime) -> bool:
        """Check if it's force exit time (15:15 IST)"""
        try:
            exit_hour, exit_min = map(int, self.settings.FORCE_EXIT_TIME.split(":"))
            return candle_time.hour >= exit_hour and candle_time.minute >= exit_min
        except Exception:
            return False
    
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
        costs += turnover * (self.brokerage / 100)
        costs += turnover * (self.stt / 100)
        costs += turnover * (self.exchange_charges / 100)
        costs += costs * (self.gst / 100)
        costs += turnover * (self.stamp_duty / 100)
        
        return costs
    
    def _record_all_equity(self, timestamp: datetime):
        """Record current equity for all experiments"""
        for name, state in self.experiment_states.items():
            unrealized_pnl = 0.0
            equity = state.current_capital + state.risk_engine.daily_pnl + unrealized_pnl
            state.peak_capital = max(state.peak_capital, equity)
            drawdown = state.peak_capital - equity
            drawdown_pct = (drawdown / state.peak_capital * 100) if state.peak_capital > 0 else 0
            
            state.equity_curve.append({
                "timestamp": timestamp.isoformat(),
                "equity": round(equity, 2),
                "drawdown": round(drawdown, 2),
                "drawdown_pct": round(drawdown_pct, 2)
            })
    
    def _reset_experiment_state(self, state: ExperimentState):
        """Reset experiment state for new backtest"""
        state.trades = []
        state.equity_curve = []
        state.rejected_signals = 0
        state.current_positions = {}
        state.current_capital = self.settings.INITIAL_CAPITAL
        state.peak_capital = self.settings.INITIAL_CAPITAL
        state.risk_engine.daily_pnl = 0.0
        state.risk_engine.trades_today = 0
        state.risk_engine.open_positions = 0
        state.risk_engine.last_reset_date = datetime.now().date()
    
    def _filter_market_hours(self, df: pd.DataFrame) -> pd.DataFrame:
        """Keep only market hours candles"""
        market_open = pd.Timestamp("09:15").time()
        market_close = pd.Timestamp("15:15").time()
        
        mask = (df.index.time >= market_open) & (df.index.time <= market_close)
        return df[mask]
    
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
        costs += turnover * (self.brokerage / 100)
        costs += turnover * (self.stt / 100)
        costs += turnover * (self.exchange_charges / 100)
        costs += costs * (self.gst / 100)
        costs += turnover * (self.stamp_duty / 100)
        
        return costs
    
    def _build_config(self, experiment_name: str) -> BacktestConfig:
        return BacktestConfig(
            symbol=self.settings.SYMBOL,
            timeframe=self.settings.TIMEFRAME,
            period_start=self.experiment_states[experiment_name].equity_curve[0]["timestamp"] 
                          if self.experiment_states[experiment_name].equity_curve else "",
            period_end=self.experiment_states[experiment_name].equity_curve[-1]["timestamp"] 
                          if self.experiment_states[experiment_name].equity_curve else "",
            initial_capital=self.settings.INITIAL_CAPITAL,
            max_risk_per_trade=self.settings.MAX_RISK_PER_TRADE,
            daily_loss_limit=self.settings.DAILY_LOSS_LIMIT,
            max_trades_per_day=self.settings.MAX_TRADES_PER_DAY,
            max_open_positions=self.settings.MAX_OPEN_POSITIONS,
            force_exit_time=self.settings.FORCE_EXIT_TIME,
            strategy_mode=self.EXPERIMENT_CONFIG[experiment_name]["mode"],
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


def create_unified_backtest_engine(settings: Optional[Settings] = None) -> UnifiedBacktestEngine:
    return UnifiedBacktestEngine(settings)
"""Multi-experiment backtest engine with shared inference"""
import logging
from datetime import datetime, timedelta
from typing import List, Optional, Literal
from dataclasses import dataclass, field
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
    create_backtest_result, ExperimentState, SharedForecast
)

logger = logging.getLogger(__name__)


class MultiExperimentBacktestEngine:
    """Backtesting engine that runs multiple experiments with shared model inference"""

    EXPERIMENT_CONFIGS = [
        {"name": "chronos_only", "mode": "CHRONOS_ONLY", "use_chronos": True, "use_timesfm": False, "use_technical": False},
        {"name": "timesfm_only", "mode": "TIMESFM_ONLY", "use_chronos": False, "use_timesfm": True, "use_technical": False},
        {"name": "chronos_timesfm", "mode": "CHRONOS_TIMESFM", "use_chronos": True, "use_timesfm": True, "use_technical": False},
        {"name": "chronos_timesfm_technical", "mode": "CHRONOS_TIMESFM_TECHNICAL", "use_chronos": True, "use_timesfm": True, "use_technical": True},
    ]

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()

        # Production components (shared across experiments)
        self.chronos = create_chronos_forecaster()
        self.timesfm = create_timesfm_forecaster()
        self.comparator = create_comparator()
        self.indicators = create_indicators()
        self.validator = create_validator()
        self.signal_engine = create_signal_engine()

        # Transaction cost config
        self.brokerage = self.settings.BROKERAGE if hasattr(self.settings, 'BROKERAGE') else 0.0
        self.stt = self.settings.STT if hasattr(self.settings, 'STT') else 0.0
        self.exchange_charges = self.settings.EXCHANGE_CHARGES if hasattr(self.settings, 'EXCHANGE_CHARGES') else 0.0
        self.gst = self.settings.GST if hasattr(self.settings, 'GST') else 0.0
        self.stamp_duty = self.settings.STAMP_DUTY if hasattr(self.settings, 'STAMP_DUTY') else 0.0
        self.slippage_percent = self.settings.SLIPPAGE_PERCENT if hasattr(self.settings, 'SLIPPAGE_PERCENT') else 0.0

        # Initialize experiment states
        self.experiments: List[ExperimentState] = []
        for config in self.EXPERIMENT_CONFIGS:
            exp_state = ExperimentState(name=config["name"])
            exp_state.current_capital = self.settings.INITIAL_CAPITAL
            exp_state.peak_capital = self.settings.INITIAL_CAPITAL
            self.experiments.append(exp_state)

        # Shared model components (loaded once)
        self.chronos = create_chronos_forecaster()
        self.timesfm = create_timesfm_forecaster()
        self.comparator = create_comparator()
        self.indicators = create_indicators()
        self.validator = create_validator()
        self.signal_engine = create_signal_engine()

        # Transaction cost config
        self.brokerage = self.settings.BROKERAGE if hasattr(self.settings, 'BROKERAGE') else 0.0
        self.stt = self.settings.STT if hasattr(self.settings, 'STT') else 0.0
        self.exchange_charges = self.settings.EXCHANGE_CHARGES if hasattr(self.settings, 'EXCHANGE_CHARGES') else 0.0
        self.gst = self.settings.GST if hasattr(self.settings, 'GST') else 0.0
        self.stamp_duty = self.settings.STAMP_DUTY if hasattr(self.settings, 'STAMP_DUTY') else 0.0
        self.slippage_percent = self.settings.SLIPPAGE_PERCENT if hasattr(self.settings, 'SLIPPAGE_PERCENT') else 0.0

        # Model loading state
        self._chronos_loaded = False
        self._timesfm_loaded = False

        # Cache for shared forecasts
        self._forecast_cache: dict = {}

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

    def _ensure_models_loaded(self):
        """Load models lazily on first use"""
        if not self._chronos_loaded:
            self.chronos.load_model()
            self._chronos_loaded = True
        if not self._timesfm_loaded:
            self.timesfm.load_model()
            self._timesfm_loaded = True

    def run(self, df: pd.DataFrame) -> List[BacktestResult]:
        """
        Run backtest on historical data for all experiments in single pass

        Args:
            df: DataFrame with OHLCV data, datetime index (IST)

        Returns:
            List of BacktestResult, one per experiment
        """
        logger.info(f"Starting multi-experiment backtest with {len(df)} candles")

        # Validate data
        val_result = self.validator.validate_dataframe(df)
        if not val_result:
            raise ValueError(f"Data validation failed: {val_result.errors}")

        # Filter to market hours
        df = self._filter_market_hours(df)

        # Initialize all experiment states
        self._reset_all_states()

        # Load models once
        self._ensure_models_loaded()

        # Process each completed candle
        for i in range(50, len(df)):  # Need min history for indicators/forecasting
            candle_time = df.index[i]
            current_candle = df.iloc[i]

            # Historical data up to current candle (inclusive)
            history_df = df.iloc[:i+1]

            # Process this candle for all experiments
            self._process_candle_all_experiments(history_df, current_candle, candle_time)

            # Record equity for all experiments
            self._record_equity_all(candle_time)

        # Force close any remaining positions at end
        last_price = float(df["close"].iloc[-1])
        last_time = df.index[-1]
        for exp in self.experiments:
            if exp.current_positions:
                self._force_close_all_experiment(exp, last_price, df.index[-1], "END_OF_DATA")

        # Calculate metrics for each experiment
        results = []
        for exp in self.experiments:
            metrics = calculate_metrics(exp.trades, self._build_config(exp), exp.equity_curve)
            metrics.rejected_signals = exp.rejected_signals
            metrics.executed_signals = exp.executed_signals

            result = create_backtest_result(
                config=self._build_config(exp),
                trades=exp.trades,
                metrics=metrics,
                equity_curve=exp.equity_curve
            )
            results.append(result)

            logger.info(f"Experiment {exp.name}: {len(exp.trades)} trades, Net P&L: Rs.{metrics.net_pnl:.2f}")

        return results

    def _reset_all_states(self):
        """Reset all experiment states"""
        for exp in self.experiments:
            exp.trades = []
            exp.current_positions = {}
            exp.current_capital = self.settings.INITIAL_CAPITAL
            exp.peak_capital = self.settings.INITIAL_CAPITAL
            exp.daily_pnl = 0.0
            exp.trades_today = 0
            exp.open_positions = 0
            exp.last_reset_date = datetime.now().date()
            exp.equity_curve = []
            exp.rejected_signals = 0
            exp.executed_signals = 0

    def _filter_market_hours(self, df: pd.DataFrame) -> pd.DataFrame:
        """Keep only market hours candles"""
        market_open = pd.Timestamp("09:15").time()
        market_close = pd.Timestamp("15:15").time()

        mask = (df.index.time >= market_open) & (df.index.time <= market_close)
        return df[mask]

    def _process_candle_all_experiments(self, history_df: pd.DataFrame, current_candle: pd.Series, candle_time: datetime):
        """Process a single completed candle for all experiments"""
        current_price = float(current_candle["close"])
        current_candle_index = len(history_df) - 1

        # Calculate indicators ONCE on history up to current candle
        df_with_indicators = self.indicators.calculate_all(history_df)
        latest_indicators = self.indicators.get_latest_indicators(df_with_indicators)

        # Get forecasts ONCE (shared across experiments)
        chronos_fc, timesfm_fc = self._get_forecasts(history_df["close"].values)

        # Process for each experiment
        for exp in self.experiments:
            # Find experiment config
            exp_config = next(c for c in self.EXPERIMENT_CONFIGS if c["name"] == exp.name)

            # Get forecasts based on experiment config
            chronos_fc = chronos_fc if exp_config["use_chronos"] else None
            timesfm_fc = timesfm_fc if exp_config["use_timesfm"] else None

            # Skip if required model not used
            if exp_config["use_chronos"] and chronos_fc is None:
                exp.rejected_signals += 1
                continue
            if exp_config["use_timesfm"] and timesfm_fc is None:
                exp.rejected_signals += 1
                continue

            # Compare forecasts (only use models that are enabled)
            comparison = self.comparator.compare(
                chronos_fc if exp_config["use_chronos"] else None,
                timesfm_fc if exp_config["use_timesfm"] else None
            )

            # Generate signal (passing technical only if enabled)
            technical = latest_indicators if exp_config["use_technical"] else None
            signal = self.signal_engine.generate_signal(
                chronos_fc if exp_config["use_chronos"] else None,
                timesfm_fc if exp_config["use_timesfm"] else None,
                latest_indicators
            )

            current_price = float(current_candle["close"])
            current_candle_index = len(history_df) - 1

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

                # Risk check - use per-experiment risk engine
                risk_engine = create_risk_engine(self.settings)
                risk_engine.daily_pnl = exp.daily_pnl
                risk_engine.trades_today = exp.trades_today
                risk_engine.open_positions = exp.open_positions
                risk_engine.last_reset_date = exp.last_reset_date

                risk_result = risk_engine.validate_proposal(proposal)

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
                        entry_time=candle_time,
                        entry_candle_index=len(history_df) - 1,
                        trade_id=f"BT{len([t for e in self.experiments for t in e.trades]):04d}",
                        chronos_forecast=chronos_fc if exp_config["use_chronos"] else None,
                        timesfm_forecast=timesfm_fc if exp_config["use_timesfm"] else None,
                        forecast_comparison=comparison,
                        finbert_result=None,
                        system_confidence_score=signal.system_confidence_score,
                        technical_indicators=latest_indicators
                    )

                    exp.current_positions[position.trade_id] = position
                    exp.trades_today += 1
                    exp.open_positions += 1

                    # Sync risk engine state
                    exp.daily_pnl = risk_engine.daily_pnl
                    exp.trades_today = risk_engine.trades_today
                    exp.open_positions = risk_engine.open_positions
                    exp.last_reset_date = risk_engine.last_reset_date
                else:
                    exp.rejected_signals += 1

            # Update existing positions
            self._update_positions(exp, history_df, current_price, current_candle, candle_time)

            # Check force exit
            if self._is_force_exit_time(candle_time):
                self._force_close_all_experiment(exp, current_price, candle_time, "FORCE_EXIT_EOD")

    def _get_forecasts(self, close_prices: np.ndarray) -> tuple:
        """Get forecasts from both models (sequential)"""
        context = close_prices[-self.settings.CHRONOS_CONTEXT_LENGTH:]

        chronos_fc = self.chronos.forecast(context)
        timesfm_fc = self.timesfm.forecast(context)

        return chronos_fc, timesfm_fc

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

    def _update_positions(self, exp: ExperimentState, history_df: pd.DataFrame, current_price: float, current_candle: pd.Series, candle_time: datetime):
        """Check and close positions based on SL/target/force exit/timeout"""
        to_close = []

        for trade_id, pos in list(exp.current_positions.items()):
            exit_reason = None
            exit_price = current_price

            # Check holding period timeout
            max_holding = self.settings.MAX_HOLDING_CANDLES
            candles_held = (len(history_df) - 1) - pos.entry_candle_index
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
                exp.executed_signals += 1
                to_close.append((trade_id, exit_reason, exit_price))

        for trade_id, reason, price in to_close:
            self._close_position(exp, trade_id, reason, price, candle_time)

    def _close_position(self, exp: ExperimentState, trade_id: str, reason: str, exit_price: float, exit_time: datetime):
        """Close a position and record trade"""
        pos = exp.current_positions.pop(trade_id)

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

        exp.trades.append(trade)
        exp.daily_pnl += net_pnl

        logger.info(f"BACKTEST TRADE [{exp.name}]: {pos.side} {pos.quantity} {pos.symbol} @ {exit_price:.2f} "
                   f"P&L: Rs.{net_pnl:.2f} ({pnl_pct:.2f}%) Reason: {reason}")

    def _force_close_all_experiment(self, exp: ExperimentState, current_price: float, current_time: datetime, reason: str):
        """Force close all open positions for an experiment"""
        trade_ids = list(exp.current_positions.keys())
        for trade_id in trade_ids:
            self._close_position(exp, trade_id, reason, current_price, current_time)
        logger.warning(f"FORCE CLOSED ALL POSITIONS [{exp.name}]: {reason}")

    def _is_force_exit_time(self, candle_time: datetime) -> bool:
        """Check if it's force exit time (15:15 IST)"""
        try:
            exit_hour, exit_min = map(int, self.settings.FORCE_EXIT_TIME.split(":"))
            return candle_time.hour >= exit_hour and candle_time.minute >= exit_min
        except Exception:
            return False

    def _record_equity_all(self, timestamp: datetime):
        """Record current equity for drawdown tracking for all experiments"""
        for exp in self.experiments:
            unrealized_pnl = 0.0
            # For simplicity, use last close price for all positions
            equity = exp.current_capital + exp.daily_pnl + unrealized_pnl
            exp.peak_capital = max(exp.peak_capital, equity)
            drawdown = exp.peak_capital - equity
            drawdown_pct = (drawdown / exp.peak_capital * 100) if exp.peak_capital > 0 else 0

            exp.equity_curve.append({
                "timestamp": timestamp.isoformat(),
                "equity": round(equity, 2),
                "drawdown": round(drawdown, 2),
                "drawdown_pct": round(drawdown_pct, 2)
            })

    def _build_config(self, exp: ExperimentState) -> BacktestConfig:
        return BacktestConfig(
            symbol=self.settings.SYMBOL,
            timeframe=self.settings.TIMEFRAME,
            period_start=exp.equity_curve[0]["timestamp"] if exp.equity_curve else "",
            period_end=exp.equity_curve[-1]["timestamp"] if exp.equity_curve else "",
            initial_capital=self.settings.INITIAL_CAPITAL,
            max_risk_per_trade=self.settings.MAX_RISK_PER_TRADE,
            daily_loss_limit=self.settings.DAILY_LOSS_LIMIT,
            max_trades_per_day=self.settings.MAX_TRADES_PER_DAY,
            max_open_positions=self.settings.MAX_OPEN_POSITIONS,
            force_exit_time=self.settings.FORCE_EXIT_TIME,
            strategy_mode=exp.name,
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

    def _ensure_models_loaded(self):
        """Load models lazily on first use"""
        if not self._chronos_loaded:
            self.chronos.load_model()
            self._chronos_loaded = True
        if not self._timesfm_loaded:
            self.timesfm.load_model()
            self._timesfm_loaded = True

    def _filter_market_hours(self, df: pd.DataFrame) -> pd.DataFrame:
        """Keep only market hours candles"""
        market_open = pd.Timestamp("09:15").time()
        market_close = pd.Timestamp("15:15").time()

        mask = (df.index.time >= market_open) & (df.index.time <= market_close)
        return df[mask]

    def _reset_all_states(self):
        """Reset all experiment states"""
        for exp in self.experiments:
            exp.trades = []
            exp.current_positions = {}
            exp.current_capital = self.settings.INITIAL_CAPITAL
            exp.peak_capital = self.settings.INITIAL_CAPITAL
            exp.daily_pnl = 0.0
            exp.trades_today = 0
            exp.open_positions = 0
            exp.last_reset_date = datetime.now().date()
            exp.equity_curve = []
            exp.rejected_signals = 0
            exp.executed_signals = 0


def create_multi_experiment_backtest_engine(settings: Optional[Settings] = None) -> MultiExperimentBacktestEngine:
    return MultiExperimentBacktestEngine(settings)
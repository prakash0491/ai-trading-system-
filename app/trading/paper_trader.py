"""Paper trading execution engine"""
import logging
import csv
import os
from datetime import datetime
from typing import Optional, Literal
from dataclasses import dataclass, asdict

from app.config import get_settings
from app.risk.risk_engine import RiskEngine, TradeProposal, RiskCheckResult, create_risk_engine
from app.strategy.signal_engine import SignalResult

logger = logging.getLogger(__name__)


@dataclass
class PaperPosition:
    """Active paper trading position"""
    symbol: str
    side: Literal["LONG", "SHORT"]
    quantity: int
    entry_price: float
    stop_loss: float
    target_price: Optional[float]
    entry_time: datetime
    entry_candle_index: int = 0
    trade_id: str = ""
    
    # Metadata for logging
    chronos_forecast: Optional[dict] = None
    timesfm_forecast: Optional[dict] = None
    forecast_comparison: Optional[dict] = None
    finbert_result: Optional[dict] = None
    system_confidence_score: float = 0.0
    technical_indicators: Optional[dict] = None


@dataclass
class TradeRecord:
    """Completed trade record for CSV logging"""
    timestamp: str
    symbol: str
    timeframe: str
    side: str
    quantity: int
    entry_price: float
    exit_price: float
    stop_loss: float
    target_price: Optional[float]
    exit_reason: str
    chronos_forecast: str
    timesfm_forecast: str
    forecast_agreement: str
    finbert_sentiment: str
    system_confidence_score: float
    pnl: float
    pnl_percentage: float
    trade_status: str


class PaperTrader:
    """Paper trading execution engine with CSV logging"""
    
    def __init__(self, risk_engine: Optional[RiskEngine] = None):
        self.settings = risk_engine.settings if risk_engine else get_settings()
        self.risk_engine = risk_engine or create_risk_engine()
        self.positions: dict[str, PaperPosition] = {}
        self.trade_counter = 0
        self.csv_path = self.settings.TRADES_CSV
        self._ensure_csv_exists()
    
    def _ensure_csv_exists(self):
        """Create CSV file with headers if it doesn't exist"""
        if not self.csv_path.exists():
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "symbol", "timeframe", "side", "quantity",
                    "entry_price", "exit_price", "stop_loss", "target_price",
                    "exit_reason", "chronos_forecast", "timesfm_forecast",
                    "forecast_agreement", "finbert_sentiment",
                    "system_confidence_score", "pnl", "pnl_percentage", "trade_status"
                ])
    
    def _generate_trade_id(self) -> str:
        self.trade_counter += 1
        return f"T{datetime.now().strftime('%Y%m%d')}_{self.trade_counter:04d}"
    
    def execute_signal(self, signal: SignalResult, current_price: float) -> bool:
        """
        Execute a trading signal through risk engine and paper trading.
        Returns True if trade was executed.
        """
        if signal.signal == "NO_TRADE":
            logger.info(f"Signal: NO_TRADE - {signal.reason}")
            return False
        
        # Determine stop loss and target based on ATR or fixed %
        atr = signal.technical_indicators.get("atr", current_price * 0.01)
        if atr <= 0:
            atr = current_price * 0.01
        
        if signal.signal == "LONG":
            stop_loss = current_price - (atr * 1.5)  # 1.5x ATR
            target = current_price + (atr * 3.0)     # 3x ATR (2:1 R:R)
        else:
            stop_loss = current_price + (atr * 1.5)
            target = current_price - (atr * 3.0)
        
        # Initial quantity (will be adjusted by risk engine)
        initial_qty = 100  # Will be capped by risk
        
        # Create proposal
        proposal = TradeProposal(
            symbol=self.settings.SYMBOL,
            side=signal.signal,
            entry_price=current_price,
            stop_loss=round(stop_loss, 2),
            target_price=round(target, 2),
            quantity=initial_qty,
            confidence=signal.system_confidence_score
        )
        
        # Risk check - ABSOLUTE AUTHORITY
        risk_result = self.risk_engine.validate_proposal(proposal)
        
        if not risk_result.approved:
            logger.warning(f"RISK REJECTED: {risk_result.reason}")
            return False
        
        # Execute paper trade
        position = PaperPosition(
            symbol=self.settings.SYMBOL,
            side=signal.signal,
            quantity=risk_result.adjusted_quantity,
            entry_price=current_price,
            stop_loss=round(stop_loss, 2),
            target_price=proposal.target_price,
            entry_time=datetime.now(),
            trade_id=self._generate_trade_id(),
            chronos_forecast=signal.chronos_forecast,
            timesfm_forecast=signal.timesfm_forecast,
            forecast_comparison=signal.forecast_comparison,
            finbert_result=signal.finbert_result,
            system_confidence_score=signal.system_confidence_score,
            technical_indicators=signal.technical_indicators
        )
        
        self.positions[position.trade_id] = position
        self.risk_engine.record_trade_open()
        
        logger.info(f"PAPER TRADE OPENED: {position.side} {position.quantity} {position.symbol} @ {position.entry_price:.2f} "
                   f"SL: {position.stop_loss:.2f} Target: {position.target_price:.2f} "
                   f"Risk: ₹{risk_result.max_risk_amount:.2f}")
        
        return True
    
    def update_positions(self, current_price: float, current_time: Optional[datetime] = None):
        """Check and close positions based on stop loss, target, or force exit"""
        if current_time is None:
            current_time = datetime.now()
        
        # Check force exit
        if self.risk_engine.should_force_exit(current_time):
            self._force_close_all(current_price, current_time, "FORCE_EXIT_EOD")
            return
        
        # Check each position
        to_close = []
        for trade_id, pos in self.positions.items():
            exit_reason = None
            exit_price = current_price
            
            if pos.side == "LONG":
                if current_price <= pos.stop_loss:
                    exit_reason = "STOP_LOSS"
                    exit_price = pos.stop_loss
                elif pos.target_price and current_price >= pos.target_price:
                    exit_reason = "TARGET_HIT"
                    exit_price = pos.target_price
            
            elif pos.side == "SHORT":
                if current_price >= pos.stop_loss:
                    exit_reason = "STOP_LOSS"
                    exit_price = pos.stop_loss
                elif pos.target_price and current_price <= pos.target_price:
                    exit_reason = "TARGET_HIT"
                    exit_price = pos.target_price
            
            if exit_reason:
                to_close.append((trade_id, exit_reason, exit_price))
        
        for trade_id, reason, price in to_close:
            self._close_position(trade_id, reason, price, current_time)
    
    def _close_position(self, trade_id: str, reason: str, exit_price: float, exit_time: datetime):
        """Close a position and record trade"""
        pos = self.positions.pop(trade_id)
        
        # Calculate P&L
        if pos.side == "LONG":
            pnl = (exit_price - pos.entry_price) * pos.quantity
        else:
            pnl = (pos.entry_price - exit_price) * pos.quantity
        
        pnl_pct = (pnl / (pos.entry_price * pos.quantity)) * 100
        
        # Record in risk engine
        self.risk_engine.record_trade_close(pnl)
        
        # Log to CSV
        self._log_trade(TradeRecord(
            timestamp=exit_time.isoformat(),
            symbol=pos.symbol,
            timeframe=self.settings.TIMEFRAME,
            side=pos.side,
            quantity=pos.quantity,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            stop_loss=pos.stop_loss,
            target_price=pos.target_price,
            exit_reason=reason,
            chronos_forecast=str(pos.chronos_forecast) if pos.chronos_forecast else "N/A",
            timesfm_forecast=str(pos.timesfm_forecast) if pos.timesfm_forecast else "N/A",
            forecast_agreement=pos.forecast_comparison.get("forecast_agreement", "N/A") if pos.forecast_comparison else "N/A",
            finbert_sentiment=pos.finbert_result.get("sentiment", "N/A") if pos.finbert_result else "N/A",
            system_confidence_score=pos.system_confidence_score,
            pnl=round(pnl, 2),
            pnl_percentage=round(pnl_pct, 2),
            trade_status="CLOSED"
        ))
        
        logger.info(f"PAPER TRADE CLOSED: {pos.side} {pos.quantity} {pos.symbol} @ {exit_price:.2f} "
                   f"P&L: ₹{pnl:.2f} ({pnl_pct:.2f}%) Reason: {reason}")
    
    def _force_close_all(self, current_price: float, current_time: datetime, reason: str):
        """Force close all open positions"""
        trade_ids = list(self.positions.keys())
        for trade_id in trade_ids:
            self._close_position(trade_id, reason, current_price, current_time)
        logger.warning(f"FORCE CLOSED ALL POSITIONS: {reason}")
    
    def _log_trade(self, record: TradeRecord):
        """Append trade record to CSV"""
        with open(self.csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                record.timestamp, record.symbol, record.timeframe, record.side,
                record.quantity, record.entry_price, record.exit_price,
                record.stop_loss, record.target_price, record.exit_reason,
                record.chronos_forecast, record.timesfm_forecast,
                record.forecast_agreement, record.finbert_sentiment,
                record.system_confidence_score, record.pnl, record.pnl_percentage,
                record.trade_status
            ])
    
    def get_open_positions(self) -> list[PaperPosition]:
        """Get all open positions"""
        return list(self.positions.values())
    
    def get_portfolio_value(self, current_price: float) -> float:
        """Calculate current portfolio value including unrealized P&L"""
        base_capital = self.settings.INITIAL_CAPITAL
        realized_pnl = self.risk_engine.daily_pnl
        unrealized_pnl = 0.0
        
        for pos in self.positions.values():
            if pos.side == "LONG":
                unrealized_pnl += (current_price - pos.entry_price) * pos.quantity
            else:
                unrealized_pnl += (pos.entry_price - current_price) * pos.quantity
        
        return base_capital + realized_pnl + unrealized_pnl


def create_paper_trader(risk_engine=None) -> PaperTrader:
    """Factory function to create PaperTrader"""
    return PaperTrader(risk_engine)
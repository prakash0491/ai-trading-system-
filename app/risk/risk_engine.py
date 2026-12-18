"""Deterministic risk management engine"""
import logging
from datetime import datetime, time
from typing import Optional, Literal
from dataclasses import dataclass
from pydantic import BaseModel, Field, field_validator

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class TradeProposal(BaseModel):
    """Validated trade proposal before risk check"""
    symbol: str
    side: Literal["LONG", "SHORT"]
    entry_price: float = Field(gt=0)
    stop_loss: float = Field(gt=0)
    target_price: Optional[float] = Field(default=None, gt=0)
    quantity: int = Field(gt=0)
    confidence: float = Field(ge=0, le=1)
    
    @field_validator("stop_loss", mode="after")
    @classmethod
    def validate_stop_loss(cls, v, info):
        entry = info.data.get("entry_price")
        side = info.data.get("side")
        if entry is not None and side is not None:
            if side == "LONG" and v >= entry:
                raise ValueError("LONG stop_loss must be below entry_price")
            if side == "SHORT" and v <= entry:
                raise ValueError("SHORT stop_loss must be above entry_price")
        return v
    
    @field_validator("target_price", mode="after")
    @classmethod
    def validate_target(cls, v, info):
        if v is not None:
            entry = info.data.get("entry_price")
            side = info.data.get("side")
            if entry is not None and side is not None:
                if side == "LONG" and v <= entry:
                    raise ValueError("LONG target must be above entry_price")
                if side == "SHORT" and v >= entry:
                    raise ValueError("SHORT target must be below entry_price")
        return v


@dataclass
class RiskCheckResult:
    """Result of risk validation"""
    approved: bool
    reason: str
    adjusted_quantity: int = 0
    max_risk_amount: float = 0.0
    risk_per_share: float = 0.0


class RiskEngine:
    """Deterministic risk management with absolute authority"""
    
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.daily_pnl: float = 0.0
        self.trades_today: int = 0
        self.open_positions: int = 0
        self.last_reset_date: datetime = datetime.now().date()
    
        self.event_time = None
        self.capital = self.settings.INITIAL_CAPITAL

    def advance(self, when):
        if when.tzinfo is None or (self.event_time and when < self.event_time):
            raise ValueError("Expected ordered, aware events")
        if self.event_time is None:
            self.last_reset_date = when.date()
        self.event_time = when
        self._reset_daily_counters()

    def _reset_daily_counters(self):
        """Reset daily counters if new day"""
        today = (self.event_time or datetime.now()).date()
        if today > self.last_reset_date:
            self.daily_pnl = 0.0
            self.trades_today = 0
            self.last_reset_date = today
            logger.info("Daily risk counters reset")
    
    def validate_proposal(self, proposal: TradeProposal) -> RiskCheckResult:
        """
        Validate trade proposal against risk rules.
        This is the absolute authority - no AI can override.
        """
        self._reset_daily_counters()
        
        # Calculate risk per share
        risk_per_share = abs(proposal.entry_price - proposal.stop_loss)
        if risk_per_share <= 0:
            return RiskCheckResult(
                approved=False,
                reason="Invalid stop loss: risk per share <= 0",
                risk_per_share=0
            )
        
        # Maximum quantity based on risk per trade
        max_qty_by_risk = int(self.settings.MAX_RISK_PER_TRADE / risk_per_share)
        if max_qty_by_risk <= 0:
            return RiskCheckResult(
                approved=False,
                reason=f"Risk per share (₹{risk_per_share:.2f}) exceeds max risk per trade (₹{self.settings.MAX_RISK_PER_TRADE})",
                risk_per_share=risk_per_share
            )
        
        # Apply quantity limit
        approved_qty = min(proposal.quantity, max_qty_by_risk)
        max_risk_amount = approved_qty * risk_per_share
        
        # Check daily loss limit
        potential_loss = max_risk_amount
        if self.daily_pnl - potential_loss < -self.settings.DAILY_LOSS_LIMIT:
            return RiskCheckResult(
                approved=False,
                reason=f"Daily loss limit would be exceeded: current P&L ₹{self.daily_pnl:.2f}, potential loss ₹{potential_loss:.2f}, limit ₹{self.settings.DAILY_LOSS_LIMIT}",
                risk_per_share=risk_per_share
            )
        
        # Check max trades per day
        if self.trades_today >= self.settings.MAX_TRADES_PER_DAY:
            return RiskCheckResult(
                approved=False,
                reason=f"Max trades per day reached: {self.trades_today}/{self.settings.MAX_TRADES_PER_DAY}",
                risk_per_share=risk_per_share
            )
        
        # Check max open positions
        if self.open_positions >= self.settings.MAX_OPEN_POSITIONS:
            return RiskCheckResult(
                approved=False,
                reason=f"Max open positions reached: {self.open_positions}/{self.settings.MAX_OPEN_POSITIONS}",
                risk_per_share=risk_per_share
            )
        
        # Check force exit time
        if self._is_near_force_exit():
            return RiskCheckResult(
                approved=False,
                reason="Near force exit time (15:15 IST), no new trades",
                risk_per_share=risk_per_share
            )
        
        # Check capital availability (simplified)
        required_capital = approved_qty * proposal.entry_price
        available_capital = self.capital
        if required_capital > available_capital * 0.9:  # 90% margin
            # Adjust quantity
            max_affordable = int((available_capital * 0.9) / proposal.entry_price)
            if max_affordable <= 0:
                return RiskCheckResult(
                    approved=False,
                    reason=f"Insufficient capital: need ₹{required_capital:.2f}, available ₹{available_capital:.2f}",
                    risk_per_share=risk_per_share
                )
            approved_qty = min(approved_qty, max_affordable)
            max_risk_amount = approved_qty * risk_per_share
        
        # Final validation
        if approved_qty <= 0:
            return RiskCheckResult(
                approved=False,
                reason="Adjusted quantity is zero",
                risk_per_share=risk_per_share
            )
        
        return RiskCheckResult(
            approved=True,
            reason="Risk check passed",
            adjusted_quantity=approved_qty,
            max_risk_amount=max_risk_amount,
            risk_per_share=risk_per_share
        )
    
    def _is_near_force_exit(self) -> bool:
        """Check if we're within 15 minutes of force exit"""
        try:
            exit_hour, exit_min = map(int, self.settings.FORCE_EXIT_TIME.split(":"))
            exit_time = time(exit_hour, exit_min)
            now = (self.event_time or datetime.now()).time()
            
            # Convert to minutes for comparison
            exit_minutes = exit_hour * 60 + exit_min
            now_minutes = now.hour * 60 + now.minute
            
            return (exit_minutes - now_minutes) <= 15
        except Exception:
            return False
    
    def record_trade_open(self):
        """Record trade opening"""
        self.trades_today += 1
        self.open_positions += 1
    
    def record_trade_close(self, pnl: float):
        """Record trade closing with P&L"""
        self.open_positions = max(0, self.open_positions - 1)
        self.daily_pnl += pnl
        self.capital = round(self.capital + pnl, 2)
        logger.info(f"Trade closed: P&L ₹{pnl:.2f}, Daily P&L ₹{self.daily_pnl:.2f}")
    
    def get_status(self) -> dict:
        """Get current risk engine status"""
        self._reset_daily_counters()
        return {
            "daily_pnl": self.daily_pnl,
            "trades_today": self.trades_today,
            "open_positions": self.open_positions,
            "daily_loss_limit": self.settings.DAILY_LOSS_LIMIT,
            "max_trades_per_day": self.settings.MAX_TRADES_PER_DAY,
            "max_open_positions": self.settings.MAX_OPEN_POSITIONS,
            "remaining_loss_capacity": self.settings.DAILY_LOSS_LIMIT + self.daily_pnl,
            "remaining_trades": self.settings.MAX_TRADES_PER_DAY - self.trades_today
        }
    
    def should_force_exit(self, check_time: datetime = None) -> bool:
        """Check if all positions should be force closed"""
        try:
            exit_hour, exit_min = map(int, self.settings.FORCE_EXIT_TIME.split(":"))
            if check_time is None:
                check_time = datetime.now()
            now = check_time.time()
            exit_time = time(exit_hour, exit_min)
            return now >= exit_time
        except Exception:
            return False


def create_risk_engine(settings: Optional[Settings] = None) -> RiskEngine:
    """Factory function to create RiskEngine"""
    return RiskEngine(settings)
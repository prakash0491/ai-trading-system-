"""Backtest result data structures"""
from dataclasses import dataclass, asdict, field
from datetime import datetime
from typing import Optional, List, Dict, Any, TYPE_CHECKING
import json

if TYPE_CHECKING:
    from app.trading.paper_trader import PaperPosition


@dataclass
class SharedForecast:
    """Shared forecast data for a single decision timestamp across all experiments"""
    decision_timestamp: str
    chronos_forecast: Optional[Dict[str, Any]]
    timesfm_forecast: Optional[Dict[str, Any]]
    technical_indicators: Optional[Dict[str, Any]]
    forecast_comparison: Optional[Dict[str, Any]]


@dataclass
class ExperimentState:
    """Independent state for each experiment"""
    name: str
    trades: List['BacktestTrade'] = field(default_factory=list)
    current_positions: Dict[str, 'PaperPosition'] = field(default_factory=dict)
    current_capital: float = 0.0
    peak_capital: float = 0.0
    daily_pnl: float = 0.0
    trades_today: int = 0
    open_positions: int = 0
    last_reset_date: Optional[datetime] = None
    equity_curve: List[Dict[str, Any]] = field(default_factory=list)
    rejected_signals: int = 0
    executed_signals: int = 0
    
    def __post_init__(self):
        if self.last_reset_date is None:
            self.last_reset_date = datetime.now().date()


@dataclass
class BacktestTrade:
    """Completed trade from backtest"""
    entry_timestamp: str
    exit_timestamp: str
    symbol: str
    timeframe: str
    side: str
    quantity: int
    entry_price: float
    exit_price: float
    stop_loss: float
    target_price: Optional[float]
    exit_reason: str
    pnl: float
    pnl_percentage: float
    holding_minutes: int
    chronos_forecast: Optional[Dict[str, Any]]
    timesfm_forecast: Optional[Dict[str, Any]]
    forecast_agreement: str
    system_confidence_score: float
    transaction_costs: float
    slippage: float
    entry_fee: float = 0
    exit_fee: float = 0
    gross_pnl: float = 0


@dataclass
class BacktestMetrics:
    """Calculated backtest metrics"""
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    
    gross_pnl: float = 0.0
    total_costs: float = 0.0
    net_pnl: float = 0.0
    
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0
    
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    
    largest_win: float = 0.0
    largest_loss: float = 0.0
    
    avg_holding_minutes: float = 0.0
    
    long_trades: int = 0
    short_trades: int = 0
    
    rejected_signals: int = 0
    executed_signals: int = 0
    
    # Capital tracking
    initial_capital: float = 0.0
    final_capital: float = 0.0
    max_capital: float = 0.0
    min_capital: float = 0.0


@dataclass
class BacktestConfig:
    """Backtest configuration snapshot"""
    symbol: str
    timeframe: str
    period_start: str
    period_end: str
    initial_capital: float
    max_risk_per_trade: float
    daily_loss_limit: float
    max_trades_per_day: int
    max_open_positions: int
    force_exit_time: str
    strategy_mode: str
    brokerage: float
    stt: float
    exchange_charges: float
    gst: float
    stamp_duty: float
    slippage_percent: float
    chronos_model: str
    timesfm_model: str
    finbert_enabled: bool
    fee_assumptions: dict = field(default_factory=dict)
    assumptions: dict = field(default_factory=dict)


@dataclass
class BacktestResult:
    """Complete backtest result"""
    config: BacktestConfig
    trades: List[BacktestTrade]
    metrics: BacktestMetrics
    equity_curve: List[Dict[str, Any]]  # [{timestamp, equity, drawdown}]
    generated_at: str
    decisions: list = field(default_factory=list)
    unresolved: bool = False
    pending: bool = False
    exposure: dict = field(default_factory=dict)
    risk: dict = field(default_factory=dict)
    forecasts: list = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": asdict(self.config),
            "trades": [asdict(t) for t in self.trades],
            "metrics": asdict(self.metrics),
            "equity_curve": self.equity_curve,
            "decisions": self.decisions,
            "unresolved": self.unresolved,
            "pending": self.pending,
            "exposure": self.exposure,
            "risk": self.risk,
            "forecasts": self.forecasts,
            "generated_at": self.generated_at
        }
    
    def to_json(self, filepath: str) -> None:
        payload = self.to_dict()
        if payload["metrics"]["profit_factor"] == float("inf"):
            payload["metrics"]["profit_factor"] = None
        content = json.dumps(payload, indent=2, default=str, allow_nan=False)
        with open(filepath, 'x', encoding="utf-8") as f:
            f.write(content)


def create_backtest_result(
    config: BacktestConfig,
    trades: List[BacktestTrade],
    metrics: BacktestMetrics,
    equity_curve: List[Dict[str, Any]]
) -> BacktestResult:
    return BacktestResult(
        config=config,
        trades=trades,
        metrics=metrics,
        equity_curve=equity_curve,
        generated_at=datetime.now().isoformat()
    )
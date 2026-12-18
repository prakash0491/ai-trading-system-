"""Single event loop for historical and paper replay, with independent portfolios."""
from dataclasses import asdict, replace

from app.backtesting.metrics import calculate_metrics
from app.backtesting.result import BacktestConfig, create_backtest_result
from app.config import get_settings
from app.data.indicators import TechnicalIndicators
from app.data.validation import CandleValidator
from app.economics import Fees
from app.forecasting.chronos_model import ChronosForecaster
from app.forecasting.timesfm_model import TimesFMForecaster
from app.risk.risk_engine import create_risk_engine
from app.strategy.signal_engine import SignalEngine
from app.trading.paper_trader import PaperTrader
from app.utils.time_utils import IST


class BacktestEngine:
    STRATEGY_MODES = ("CHRONOS_ONLY", "TIMESFM_ONLY", "CHRONOS_TIMESFM",
                      "CHRONOS_TIMESFM_TECHNICAL")

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self.chronos = ChronosForecaster()
        self.timesfm = TimesFMForecaster()
        self.signal_engine = SignalEngine()
        self.validator = CandleValidator()
        self.indicators = TechnicalIndicators()
        for component in (self.chronos, self.timesfm, self.signal_engine, self.validator):
            component.settings = self.settings
        self.fees = Fees()
        self.strategy_mode = "CHRONOS_TIMESFM"

    def configure_costs(self, **costs):
        self.fees = replace(self.fees, **costs)

    def set_strategy_mode(self, mode):
        if mode not in self.STRATEGY_MODES:
            raise ValueError(f"Unsupported mode {mode}")
        self.strategy_mode = mode

    def run(self, df):
        return self.run_modes(df, {"single": self.strategy_mode})["single"]

    def run_modes(self, df, modes):
        validation = self.validator.validate_dataframe(df)
        if not validation:
            raise ValueError(validation.errors)
        df = df.tz_convert(IST).between_time(self.settings.MARKET_OPEN, self.settings.MARKET_CLOSE)
        if df.empty:
            raise ValueError("No market data")
        books = {name: PaperTrader(create_risk_engine(self.settings), self.fees) for name in modes}
        features = self.indicators.calculate_all(df)
        prices = df.close.to_numpy()
        for i, bar in enumerate(df.itertuples()):
            terminal = i == len(df)-1
            for book in books.values():
                book.on_bar(bar.Index, bar, terminal=terminal)
            if terminal or i < 49:
                continue
            latest = self.indicators.get_latest_indicators(features.iloc[:i+1])
            forecasts = {}
            for name, mode in modes.items():
                book = books[name]
                if book.position:
                    continue
                for key, model in (("CHRONOS", self.chronos), ("TIMESFM", self.timesfm)):
                    if key in mode and key not in forecasts:
                        size = getattr(self.settings, key+"_CONTEXT_LENGTH")
                        forecasts[key] = model.forecast(prices[max(0, i+1-size):i+1].copy())
                chronos = forecasts.get("CHRONOS") if "CHRONOS" in mode else None
                timesfm = forecasts.get("TIMESFM") if "TIMESFM" in mode else None
                signal = self.signal_engine.generate_signal(chronos, timesfm, latest)
                book.queue(signal)
        return {name: self._result(book, modes[name]) for name, book in books.items()}

    def _result(self, book, mode):
        s, fees = self.settings, self.fees
        curve = book.equity_curve
        config = BacktestConfig(
            symbol=s.SYMBOL, timeframe=s.TIMEFRAME, period_start=curve[0]["timestamp"],
            period_end=curve[-1]["timestamp"], initial_capital=s.INITIAL_CAPITAL,
            max_risk_per_trade=s.MAX_RISK_PER_TRADE, daily_loss_limit=s.DAILY_LOSS_LIMIT,
            max_trades_per_day=s.MAX_TRADES_PER_DAY, max_open_positions=s.MAX_OPEN_POSITIONS,
            force_exit_time=s.FORCE_EXIT_TIME, strategy_mode=mode, brokerage=fees.brokerage,
            stt=fees.stt, exchange_charges=fees.exchange_charges, gst=fees.gst,
            stamp_duty=fees.stamp_duty, slippage_percent=fees.slippage_percent,
            chronos_model=s.CHRONOS_MODEL, timesfm_model=s.TIMESFM_MODEL,
            finbert_enabled=False, fee_assumptions=asdict(fees))
        metrics = calculate_metrics(book.trades, config, curve)
        metrics.rejected_signals = sum(d["action"] == "SKIP" for d in book.decisions)
        metrics.executed_signals = book.risk_engine.open_positions + len(book.trades)
        if book.position is None and curve[-1]["equity"] != metrics.final_capital:
            raise ArithmeticError("Paper ledger does not reconcile")
        result = create_backtest_result(config, book.trades, metrics, curve)
        result.decisions = book.decisions
        result.unresolved = book.position is not None
        return result


def create_backtest_engine(settings=None):
    return BacktestEngine(settings)

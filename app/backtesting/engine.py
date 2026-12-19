"""Single event loop for historical and paper replay, with independent portfolios."""
from dataclasses import asdict, replace
from datetime import time
import pandas as pd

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

    ALL_MODES = STRATEGY_MODES + ("CASH", "TECHNICAL")

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        if (self.settings.CHRONOS_PREDICTION_LENGTH != self.settings.FORECAST_HORIZON
                or self.settings.TIMESFM_PREDICTION_LENGTH != self.settings.FORECAST_HORIZON):
            raise ValueError("Forecast horizons must agree")
        if not self.settings.MARKET_OPEN < self.settings.FORCE_EXIT_TIME <= self.settings.MARKET_CLOSE:
            raise ValueError("Exit must fall within the session")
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
        if mode not in self.ALL_MODES:
            raise ValueError(f"Unsupported mode {mode}")
        self.strategy_mode = mode

    def resume(self, df, path, *, halt=False, **options):
        """Replay an append-only CSV without inventing fills at the file boundary."""
        from contextlib import closing
        from app.trading.journal import Journal
        with closing(Journal(path, self.settings, self.fees, self.strategy_mode,
                             delay_bars=options.get('delay_bars', 0))) as journal:
            return self.run_modes(df, {"single": self.strategy_mode}, journal=journal,
                                  halt=halt, **options)["single"]

    def run(self, df, **options):
        return self.run_modes(df, {"single": self.strategy_mode}, **options)["single"]

    def run_modes(self, df, modes, *, as_of=None, sessions=None, journal=None, halt=False, evaluate_from=None, delay_bars=0):
        if not modes or any(mode not in self.ALL_MODES for mode in modes.values()):
            raise ValueError("Unsupported paper strategy")
        if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None or df.index.hasnans:
            raise ValueError("Expected timezone-aware timestamps")
        step = pd.Timedelta(minutes={"ONE_MINUTE": 1, "FIVE_MINUTE": 5,
                                    "FIFTEEN_MINUTE": 15}[self.settings.TIMEFRAME])
        cutoff = pd.Timestamp.now(tz=IST) if as_of is None else pd.Timestamp(as_of)
        if cutoff.tzinfo is None:
            raise ValueError("Use timezone-aware decision time")
        df = df.tz_convert(IST)
        df = df[df.index + step <= cutoff].between_time(
            self.settings.MARKET_OPEN, self.settings.MARKET_CLOSE, inclusive="left")
        if sessions is not None:
            if not all(day.isoformat() in sessions for day in df.index.date):
                raise ValueError("Unexpected session date")
        elif any(df.index.day_of_week >= 5):
            raise ValueError("Unexpected weekend session")
        offsets = df.index - df.index.normalize() - pd.Timedelta(self.settings.MARKET_OPEN + ":00")
        if (offsets % step != pd.Timedelta(0)).any():
            raise ValueError("Off-grid timestamp")
        gaps = df.index.to_series().diff()
        intraday = df.index.to_series().dt.normalize().diff() == pd.Timedelta(0)
        if (intraday & (gaps != step)).any():
            raise ValueError("Missing or duplicate intraday bar")
        validation = self.validator.validate_dataframe(df)
        if not validation:
            raise ValueError(validation.errors)
        if df.empty:
            raise ValueError("No market data")
        books = {name: PaperTrader(create_risk_engine(self.settings), self.fees) for name in modes}
        if (type(delay_bars) is not int or delay_bars not in (0, 1, 2)
                or (journal and (journal.book.delay_bars != delay_bars or evaluate_from))):
            raise ValueError("Unsupported replay options")
        for book in books.values():
            book.delay_bars = delay_bars
        prefix = 0
        if journal:
            books = {"single": journal.book}
            prefix = len(journal.bars)
            if len(df) < prefix or any(journal.event(row.Index, row) != saved
                                       for row, saved in zip(df.itertuples(), journal.bars)):
                raise ValueError("Input must retain the exact journal history")
            if halt and not delay_bars and not journal.book.risk_engine.locked:
                journal.halt(journal.book.last_bar + step if prefix else df.index[0])
        features = self.indicators.calculate_all(df)
        prices = df.close.to_numpy()
        for i, bar in enumerate(df.itertuples()):
            if i < prefix or (evaluate_from and bar.Index.date() < evaluate_from):
                continue
            terminal = journal is None and i == len(df)-1
            if journal:
                journal.bar(bar.Index, bar)
                # A spread observed after this bar closed cannot trigger an exit at its open.
                if halt and delay_bars:
                    if not journal.book.risk_engine.locked:
                        journal.halt(bar.Index + step)
                    continue
            else:
                for book in books.values():
                    book.on_bar(bar.Index, bar, terminal=terminal)
            if terminal or i < 49:
                continue
            warmup = max(self.settings.CHRONOS_CONTEXT_LENGTH, self.settings.TIMESFM_CONTEXT_LENGTH)
            if set(modes.values()) <= {'CASH', 'TECHNICAL'} and (delay_bars == 2 or (journal and delay_bars)):
                warmup = 50
            exit_at = pd.Timestamp.combine(bar.Index.date(), time.fromisoformat(
                self.settings.FORCE_EXIT_TIME)).tz_localize(IST)
            horizon = max(self.settings.MAX_HOLDING_CANDLES, self.settings.FORECAST_HORIZON)
            if (i+1 < warmup or bar.Index + (1+horizon+delay_bars)*step > exit_at
                    or bar.volume == 0):
                for book in books.values():
                    (journal.note if journal else book.log)(bar.Index + step, "SKIP", "warmup, volume or time")
                continue
            latest = self.indicators.get_latest_indicators(features.iloc[:i+1])
            forecasts = {}
            for name, mode in modes.items():
                book = books[name]
                if book.position or book.pending:
                    continue
                if book.risk_engine.budget() <= 2*book.fees.minimum:
                    (journal.note if journal else book.log)(bar.Index + step, "SKIP", "risk limit or fee floor")
                    continue
                for key, model in (("CHRONOS", self.chronos), ("TIMESFM", self.timesfm)):
                    if key in mode and key not in forecasts:
                        size = getattr(self.settings, key+"_CONTEXT_LENGTH")
                        try:
                            forecasts[key] = model.forecast(prices[max(0, i+1-size):i+1].copy())
                        except (TimeoutError, RuntimeError, OSError):
                            forecasts[key] = None
                            (journal.note if journal else book.log)(bar.Index + step, "ALERT", key+" unavailable")
                chronos = forecasts.get("CHRONOS") if "CHRONOS" in mode else None
                timesfm = forecasts.get("TIMESFM") if "TIMESFM" in mode else None
                if any(forecasts.get(k) is None for k in ("CHRONOS", "TIMESFM") if k in mode):
                    (journal.note if journal else book.log)(bar.Index + step, "ALERT", "required forecast missing")
                signal = self.signal_engine.generate_signal(chronos, timesfm, latest, mode=mode)
                (journal.signal if journal else book.queue)(signal)
        return {name: self._result(book, modes[name]) for name, book in books.items()}

    def _result(self, book, mode):
        s, fees = self.settings, self.fees
        curve = book.equity_curve
        config = BacktestConfig(
            symbol=s.SYMBOL, timeframe=s.TIMEFRAME, period_start=curve[0]["timestamp"],
            period_end=curve[-1]["timestamp"], initial_capital=s.INITIAL_CAPITAL,
            max_risk_per_trade=s.MAX_RISK_PER_TRADE, daily_loss_limit=s.DAILY_LOSS_LIMIT,
            max_trades_per_day=min(s.MAX_TRADES_PER_DAY, 2), max_open_positions=1,
            force_exit_time=s.FORCE_EXIT_TIME, strategy_mode=mode, brokerage=fees.brokerage,
            stt=fees.stt, exchange_charges=fees.exchange_charges, gst=fees.gst,
            stamp_duty=fees.stamp_duty, slippage_percent=fees.slippage_percent,
            chronos_model=s.CHRONOS_MODEL, timesfm_model=s.TIMESFM_MODEL,
            finbert_enabled=False, fee_assumptions=asdict(fees),
            assumptions=dict(chronos_revision=s.CHRONOS_REVISION, timesfm_revision=s.TIMESFM_REVISION,
                forecast_bars=s.FORECAST_HORIZON, max_holding_bars=s.MAX_HOLDING_CANDLES,
                extra_delay_bars=book.delay_bars, trade_fraction=.0025, daily_fraction=.005,
                weekly_fraction=.01, peak_fraction=.03))
        metrics = calculate_metrics(book.trades, config, curve)
        metrics.rejected_signals = sum(d["action"] == "SKIP" for d in book.decisions)
        metrics.executed_signals = book.risk_engine.open_positions + len(book.trades)
        if book.position is None and curve[-1]["equity"] != metrics.final_capital:
            raise ArithmeticError("Paper ledger does not reconcile")
        result = create_backtest_result(config, book.trades, metrics, curve)
        result.decisions = book.decisions
        result.forecasts = book.forecasts
        result.unresolved = book.position is not None
        result.pending = book.pending is not None
        result.risk = book.risk_engine.get_status()
        if book.position:
            result.exposure = dict(entry=book.position.entry_price, quantity=book.position.quantity,
                                   stop=book.position.stop_loss, target=book.position.target_price,
                                   entry_time=book.position.entry_time.isoformat())
            result.metrics.final_capital = curve[-1]["equity"]
        return result


def create_backtest_engine(settings=None):
    return BacktestEngine(settings)

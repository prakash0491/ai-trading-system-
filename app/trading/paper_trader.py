"""Long-only paper fills on completed, start-labelled OHLCV bars."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite

from app.backtesting.result import BacktestTrade
from app.economics import Fees, money
from app.risk.risk_engine import TradeProposal, create_risk_engine


@dataclass
class PaperPosition:
    entry_time: datetime
    quantity: int
    entry_price: float
    stop_loss: float
    target_price: float
    fee: float
    slip: float
    signal: object
    bars: int = 0


class PaperTrader:
    def __init__(self, risk_engine=None, fees=None):
        self.risk_engine = risk_engine or create_risk_engine()
        self.settings = self.risk_engine.settings
        if not self.settings.PAPER_TRADING:
            raise ValueError("Paper trading only")
        self.fees = fees or Fees()
        self.interval = timedelta(minutes={"ONE_MINUTE": 1, "FIVE_MINUTE": 5,
                                           "FIFTEEN_MINUTE": 15}[self.settings.TIMEFRAME])
        self.position = self.pending = self.last_bar = None
        self.trades, self.equity_curve, self.decisions = [], [], []
        self.forecasts = []
        self.peak = self.settings.INITIAL_CAPITAL
        self.delay_bars = 0
        self.halt_exit_at = None

    def log(self, when, action, reason):
        self.decisions.append(dict(timestamp=when.isoformat(), action=action, reason=reason))

    def halt(self, when):
        self.risk_engine.locked = True
        self.pending = None
        if self.position and self.halt_exit_at is None:
            self.halt_exit_at = when + self.delay_bars * self.interval
        self.log(when, "ALERT", "halted, awaiting executable quote" if self.position else "halted")

    def queue(self, signal):
        """Called only after evaluating a finished bar. Never fill retroactively."""
        when = self.last_bar + self.interval
        for key, output in (("chronos",signal.chronos_forecast), ("timesfm",signal.timesfm_forecast)):
            if output and "quantiles" in output and all(k in output["quantiles"] for k in ("q10","q50","q90")):
                self.forecasts.append(dict(model=key, cutoff=when.isoformat(),
                    horizon=self.settings.FORECAST_HORIZON, last=output["last_price"],
                    **{k:output["quantiles"][k][-1] for k in ("q10","q50","q90")}))
        if self.risk_engine.locked:
            self.log(when, "SKIP", "halted")
            return
        if signal.invalid:
            self.log(when, "ALERT", "invalid signal data")
            return
        if signal.signal != "LONG" or self.position or self.pending:
            self.log(when, "SKIP", signal.reason if signal.signal != "LONG" else "busy")
            return
        if self.risk_engine.budget() <= 2*self.fees.minimum:
            return self.log(when, "SKIP", "risk limit or fee floor")
        self.pending = (when + self.delay_bars*self.interval, signal)
        self.log(when, "PENDING", signal.reason)

    def _enter(self, when, price, signal):
        atr = signal.technical_indicators.get("atr")
        if atr is None or not isfinite(atr) or atr <= 0:
            return self.log(when, "SKIP", "invalid ATR")
        entry = self.fees.fill(price, "BUY")
        stop, target = money(entry - 1.5*atr), money(entry + 3*atr)
        risk = self.risk_engine
        budget = risk.budget()
        forecasts = [f["median_final"] for f in (signal.chronos_forecast, signal.timesfm_forecast) if f]
        economic_exit = min([target, *forecasts])
        # Only the previous completed volume is known at submission.
        volume = signal.technical_indicators.get("volume", 0)
        if not isfinite(volume) or volume <= 0:
            return self.log(when, "SKIP", "unknown liquidity")
        limit = min(100, int(volume*.01))
        qty = self.fees.quantity(entry, stop, economic_exit, risk.capital * .9, budget, limit)
        if not qty:
            return self.log(when, "SKIP", "cost, cash or risk")
        check = risk.validate_proposal(TradeProposal(
            symbol=self.settings.SYMBOL, side="LONG", entry_price=entry,
            stop_loss=stop, target_price=target, quantity=qty,
            confidence=signal.system_confidence_score))
        if not check.approved or check.adjusted_quantity != qty:
            return self.log(when, "SKIP", check.reason)
        self.position = PaperPosition(when, qty, entry, stop, target,
                                      self.fees.charge(entry, qty, "BUY"), entry-price, signal)
        risk.record_trade_open()
        self.log(when, "BUY", signal.reason)

    def close(self, when, price, reason):
        pos = self.position
        qty = pos.quantity
        exit_price = self.fees.fill(price, "SELL")
        fee = self.fees.charge(exit_price, qty, "SELL")
        costs = money(fee + pos.fee)
        gross = money((exit_price-pos.entry_price)*qty)
        net = money(gross-costs)
        signal = pos.signal
        self.trades.append(BacktestTrade(
            entry_timestamp=pos.entry_time.isoformat(), exit_timestamp=when.isoformat(),
            symbol=self.settings.SYMBOL, timeframe=self.settings.TIMEFRAME, side="LONG",
            quantity=qty, entry_price=pos.entry_price, exit_price=exit_price,
            stop_loss=pos.stop_loss, target_price=pos.target_price, exit_reason=reason,
            pnl=net, pnl_percentage=100*net/(qty*pos.entry_price),
            holding_minutes=int((when-pos.entry_time).total_seconds()/60),
            chronos_forecast=signal.chronos_forecast, timesfm_forecast=signal.timesfm_forecast,
            forecast_agreement=signal.forecast_comparison.get("forecast_agreement", "NONE"),
            system_confidence_score=signal.system_confidence_score, transaction_costs=costs,
            slippage=money(qty*(pos.slip+price-exit_price)), entry_fee=pos.fee,
            exit_fee=fee, gross_pnl=gross))
        self.risk_engine.record_trade_close(net)
        self.position = None
        self.log(when, "SELL", reason)
        if reason == "LATE_EXIT":
            self.halt(when)

    def get_portfolio_value(self, price):
        pos = self.position
        wealth = self.risk_engine.capital
        if not pos:
            return wealth
        quote = self.fees.fill(price, "SELL")
        return money(wealth + (quote-pos.entry_price)*pos.quantity - pos.fee
                     - self.fees.charge(quote, pos.quantity, "SELL"))

    def on_bar(self, start, bar, *, terminal=False):
        if self.last_bar is not None and start <= self.last_bar:
            raise ValueError("Duplicate or out-of-order paper bar")
        if (not all(isfinite(x) for x in (bar.open, bar.high, bar.low, bar.close, bar.volume))
                or not 0 < bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high
                or bar.volume < 0):
            raise ValueError("Invalid execution bar")
        end = start + self.interval
        self.risk_engine.advance(start)
        self.last_bar = start
        order, self.pending = self.pending, None
        tradable = bar.volume > 0
        if order and order[0] > start and not terminal:
            self.pending = order
        elif order:
            horizon = max(self.settings.FORECAST_HORIZON, self.settings.MAX_HOLDING_CANDLES)
            last = start + horizon*self.interval
            if (tradable and order[0] == start and last.date() == start.date()
                    and not self.risk_engine.should_force_exit(last - timedelta(microseconds=1))):
                self._enter(start, float(bar.open), order[1])
            else:
                self.log(start, "SKIP", "expired or untradable")
        pos = self.position
        if pos and tradable:
            pos.bars += 1
            if self.risk_engine.locked and (self.halt_exit_at is None or start >= self.halt_exit_at):
                self.close(start, float(bar.open), "RISK_HALT")
            elif start.date() != pos.entry_time.date() or self.risk_engine.should_force_exit(start):
                self.close(start, float(bar.open), "LATE_EXIT")
            elif bar.low <= pos.stop_loss:
                self.close(end, min(float(bar.open), pos.stop_loss), "STOP_LOSS")
            elif bar.high >= pos.target_price:
                self.close(end, pos.target_price, "TARGET_HIT")
            elif self.risk_engine.should_force_exit(end):
                self.close(end, float(bar.close), "FORCE_EXIT_EOD")
            elif pos.bars >= self.settings.MAX_HOLDING_CANDLES:
                self.close(end, float(bar.close), "TIMEOUT")
            elif terminal:
                self.close(end, float(bar.close), "END_OF_DATA")
        equity = self.get_portfolio_value(float(bar.close))
        halted = self.risk_engine.observe(equity)
        if (halted and self.position and tradable
                and (self.halt_exit_at is None or end >= self.halt_exit_at)):
            self.close(end, float(bar.close), "RISK_HALT")
        if self.position and not tradable:
            self.log(end, "ALERT", "unresolved position, no executable quote")
        self.peak = max(self.peak, equity)
        dd = money(self.peak - equity)
        self.equity_curve.append(dict(timestamp=end.isoformat(), equity=equity,
                                      drawdown=dd, drawdown_pct=100*dd/self.peak))


def create_paper_trader(risk_engine=None):
    return PaperTrader(risk_engine)

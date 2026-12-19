"""Deterministic multi-symbol paper portfolios. No transport or broker client."""

import json
from hashlib import sha256
from time import perf_counter
from types import SimpleNamespace

import pandas as pd

from app.config import Settings
from app.economics import Fees, money
from app.forward_rules import (
    ENTRY_DELAY,
    MAX_AGE_SECONDS,
    MAX_LATENCY_MS,
    MAX_SPREAD_BP,
    check_observation,
)
from app.market_feed import STEP
from app.paper_signals import Signals, accounts
from app.paper_trial import now
from app.risk.risk_engine import RiskEngine
from app.strategy.signal_engine import SignalResult
from app.trading.journal import encode
from app.trading.paper_trader import PaperTrader


class Portfolio:
    def __init__(self, minutes, mode, capital):
        self.minutes = minutes
        self.mode = mode
        self.initial = capital
        settings = Settings(
            _env_file=None,
            PAPER_TRADING=True,
            ENVIRONMENT="paper",
            INITIAL_CAPITAL=capital,
            MAX_RISK_PER_TRADE=capital * 0.0025,
            DAILY_LOSS_LIMIT=capital * 0.005,
            MAX_TRADES_PER_DAY=2,
            MAX_OPEN_POSITIONS=1,
            TIMEFRAME="FIVE_MINUTE",
            FORECAST_HORIZON=12,
            MAX_HOLDING_CANDLES=12,
            FORCE_EXIT_TIME="15:00",
        )
        self.book = PaperTrader(RiskEngine(settings), Fees.forward())
        # A completed bar arrives after the next open. Give orders a full bar to arrive.
        self.book.delay_bars = ENTRY_DELAY
        self.symbol = None
        self.halted = None
        self.max_dd = 0.0
        self.net = 0.0
        self.fees = 0.0
        self.wins = 0

    def step(self, stamp, rows, decisions, blocked=None):
        book = self.book
        for record in decisions:
            if record["minutes"] != self.minutes:
                continue
            missing = any(model.upper() in self.mode for model in record.get("unavailable", []))
            if missing or self.mode in record.get("invalid", []):
                blocked = blocked or "invalid model signal"
        if blocked and not self.halted:
            self.halted = blocked
            # An order already due at this bar's open predates the blocking observation.
            if book.pending and book.pending[0] > stamp:
                book.pending = None
            if not book.position and not book.pending:
                self.symbol = None
                book.halt(stamp + STEP)
        if self.halted and not book.position and not book.pending:
            return
        if self.symbol and self.symbol not in rows:
            self.halted = "missing held quote"
            book.halt(stamp + STEP)
            return
        if not rows:
            return
        held = self.symbol or sorted(rows)[0]
        old = len(book.trades)
        book.on_bar(stamp, SimpleNamespace(**rows[held]))
        if self.halted and not book.risk_engine.locked:
            book.halt(stamp + STEP)
        self.max_dd = max(self.max_dd, book.equity_curve[-1]["drawdown_pct"])
        if len(book.trades) > old:
            trade = book.trades[-1]
            self.net = money(self.net + trade.pnl)
            self.fees = money(self.fees + trade.transaction_costs)
            self.wins += int(trade.pnl > 0)
            if money(self.initial + self.net) != book.risk_engine.capital:
                raise ArithmeticError("Cash reconciliation failed")
        if book.risk_engine.locked:
            self.halted = self.halted or "risk lock"
        if book.position or book.pending:
            return
        self.symbol = None
        if self.halted or (stamp + (1 + ENTRY_DELAY + 12) * STEP).strftime("%H:%M") > "15:00":
            return
        candidates = []
        for record in decisions:
            if record["minutes"] != self.minutes:
                continue
            signal = record["signals"].get(self.mode)
            if not signal or signal["signal"] != "LONG" or signal["invalid"]:
                continue
            name = record["symbol"]
            if name in rows:
                # Compare eligible signals using information available at submission.
                # Technical signals all have the same score. Prefer tighter spreads,
                # then greater traded value, before the final stable symbol tie.
                quote = rows[name]
                spread = (quote["ask"] - quote["bid"]) / (quote["ask"] + quote["bid"])
                turnover = quote["close"] * quote["volume"]
                candidates.append((-signal["system_confidence_score"], spread, -turnover, name, signal))
        if not candidates:
            return
        *_, symbol, signal = min(candidates, key=lambda item: item[:-1])
        book.settings = book.settings.model_copy(update={"SYMBOL": symbol})
        book.queue(SignalResult(**signal))
        if book.pending:
            self.symbol = symbol

    def summary(self):
        book = self.book
        equity = book.equity_curve[-1]["equity"] if book.equity_curve else self.initial
        return dict(
            minutes=self.minutes,
            mode=self.mode,
            initial=self.initial,
            net=self.net,
            fees=self.fees,
            equity=equity,
            cash=book.risk_engine.capital,
            wins=self.wins,
            trades=len(book.trades),
            dd=self.max_dd,
            symbol=self.symbol,
            pending=bool(book.pending),
            halted=self.halted,
            quantity=book.position.quantity if book.position else 0,
            unrealized=money(equity - book.risk_engine.capital),
            risk_budget=book.risk_engine.budget(),
        )


class Fleet:
    """Durable decisions. Replaying saved batches never reruns inference."""

    def __init__(self, db, config, clock=now):
        self.db = db
        self.config = config
        self.clock = clock
        self.symbols = sorted(config["instruments"])
        self.signals = Signals(self.symbols, config["models"])
        self.books = [Portfolio(*spec) for spec in accounts(config["models"])]
        self.last = ""
        self.latest = []
        self.history_digest = sha256()
        self.decision_digest = sha256()
        self.processed = 0
        self.replayed = 0
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS batches(stamp TEXT PRIMARY KEY, body TEXT NOT NULL)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS checkpoint(id INTEGER PRIMARY KEY, digest TEXT NOT NULL)"
            )
        self.scan(replay_only=True)
        if self.replayed != db.execute("SELECT count(*) FROM batches").fetchone()[0]:
            raise ValueError("Unmatched or missing observations in decision ledger")
        head = db.execute("SELECT digest FROM checkpoint WHERE id=1").fetchone()
        if (head or self.replayed) and head != (self.decision_digest.hexdigest(),):
            raise ValueError("Decision checkpoint changed or truncated")

    def scan(self, replay_only=False, halt=False):
        new = False
        cursor = self.db.execute(
            "SELECT stamp,symbol,kind,payload FROM bars WHERE stamp>? ORDER BY stamp,symbol",
            (self.last,),
        )
        groups = {}
        for key, symbol, kind, payload in cursor:
            groups.setdefault(key, {})[symbol] = (kind, json.loads(payload))
        for key, batch in groups.items():
            if set(batch) != set(self.symbols):
                if all(kind == "warmup" for kind, _ in batch.values()):
                    continue
                break
            stamp = pd.Timestamp(key)
            warmup = all(kind == "warmup" for kind, _ in batch.values())
            existing = self.db.execute("SELECT body FROM batches WHERE stamp=?", (key,)).fetchone()
            if replay_only and not warmup and not existing:
                break
            if warmup:
                if key[:10] not in self.config["history"]:
                    raise ValueError("Unexpected warm-up day")
            else:
                day, index = divmod(self.processed, 72)
                if (
                    day >= len(self.config["dates"])
                    or key[:10] != self.config["dates"][day]
                    or stamp != stamp.normalize() + pd.Timedelta(hours=9, minutes=15) + index * STEP
                ):
                    raise ValueError("Out-of-sequence forward batch")
                self.processed += 1
            rows = {}
            ready = []
            for symbol, (kind, row) in batch.items():
                if row.get("timestamp") != key or row.get("symbol") != symbol:
                    raise ValueError("Observation metadata changed")
                if not warmup and kind not in ("missed", "observed"):
                    raise ValueError("Invalid observation type")
                if kind == "missed":
                    continue
                if not warmup:
                    if not row.get("quote_time") or not row.get("received"):
                        raise ValueError("Missing observation timestamps")
                    check_observation(row, stamp, pd.Timestamp(row["received"]))
                rows[symbol] = row
                ready.extend((symbol, n) for n in self.signals.append(stamp, symbol, row))
            if warmup:
                self.history_digest.update(encode([key, batch]).encode())
                self.last = key
                continue
            digest = sha256(encode([self.history_digest.hexdigest(), key, batch]).encode()).hexdigest()
            if existing:
                item = json.loads(existing[0])
                if item["input"] != digest:
                    raise ValueError("Observation changed after capture")
            else:
                started = perf_counter()
                bad_quote = any(
                    20000 * (row["ask"] - row["bid"]) / (row["ask"] + row["bid"]) > MAX_SPREAD_BP
                    for row in rows.values()
                )
                blocked = "manual halt" if halt else None
                if len(rows) != len(self.symbols):
                    blocked = "missed observation"
                elif bad_quote:
                    blocked = "wide quote"
                decisions = []
                if not blocked and (stamp + STEP).strftime("%H:%M") <= "14:00":
                    decisions = self.signals.evaluate_batch(ready)
                elapsed = (perf_counter() - started) * 1000
                completed = self.clock()
                if (
                    completed < stamp + STEP
                    or completed > stamp + STEP + pd.Timedelta(seconds=MAX_AGE_SECONDS)
                    or any(completed < pd.Timestamp(row["received"]) for row in rows.values())
                ):
                    blocked = blocked or "late decision"
                if elapsed > MAX_LATENCY_MS:
                    blocked = blocked or "slow inference"
                item = dict(
                    input=digest,
                    decisions=decisions,
                    blocked=blocked,
                    latency_ms=elapsed,
                    cutoff=(stamp + STEP).isoformat(),
                    completed=completed.isoformat(),
                )
            for book in self.books:
                book.step(stamp, rows, item["decisions"], item["blocked"])
            balances = [book.summary() for book in self.books]
            if existing:
                if encode(item["balances"]) != encode(balances):
                    raise ValueError("Portfolio replay mismatch")
                self.replayed += 1
                self.decision_digest.update(existing[0].encode())
            else:
                item["balances"] = balances
                payload = encode(item)
                self.decision_digest.update(payload.encode())
                with self.db:
                    self.db.execute("INSERT INTO batches VALUES (?,?)", (key, payload))
                    self.db.execute(
                        "INSERT OR REPLACE INTO checkpoint VALUES (1,?)",
                        (self.decision_digest.hexdigest(),),
                    )
                    issues = set()
                    if item["blocked"]:
                        issues.add(item["blocked"])
                    for record in item["decisions"]:
                        if record.get("unavailable") or record.get("invalid"):
                            issues.add("Model missing or invalid for " + record["symbol"])
                    if any(row["halted"] == "risk lock" for row in balances):
                        issues.add("Portfolio risk lock")
                    for reason in sorted(issues):
                        self.db.execute("INSERT INTO alerts(stamp,reason) VALUES (?,?)", (key, reason))
                new = True
            self.latest = item["decisions"]
            self.last = key
        return new

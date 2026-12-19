"""Calendar-driven observation service. Explicit local start, no order transport."""

import argparse
import csv
import json
import re
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date
from hashlib import sha256
from pathlib import Path
from threading import Event

import pandas as pd

from app.config import Settings, get_settings
from app.backtesting.engine import BacktestEngine
from app.forward_trial import follow_trial, initialize_trial, settings_for
from app.forward_rules import FIRST_ALLOWED, MAX_AGE_SECONDS, check_observation
from app.market_feed import STEP, ZONE, AngelFeed, FeedError, LoginError
from app.paper_monitor import atomic_write
from app.paper_trial import now, policy
from app.trading.journal import encode

TIMEOUT = pd.Timedelta(seconds=MAX_AGE_SECONDS)


def read_calendar(path):
    days = Path(path).read_text(encoding="utf-8-sig").splitlines()
    if not days or days != sorted(set(days)):
        raise ValueError("Supply a sorted, unique ordinary NSE session calendar")
    for day in days:
        parsed = date.fromisoformat(day)
        if parsed.isoformat() != day or parsed.weekday() >= 5 or day < FIRST_ALLOWED:
            raise ValueError("Expected ordinary weekdays after the reserved period")
    return days


def opening(day):
    return pd.Timestamp(day + " 09:15", tz=ZONE)


def build_calendar(holidays, start, end, output):
    """Generate ordinary weekdays from a reviewed NSE cash-market holiday export."""
    first = date.fromisoformat(start)
    last = date.fromisoformat(end)
    if last < first or str(first) < FIRST_ALLOWED:
        raise ValueError("Invalid calendar range")
    excluded = set()
    with holidays.open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            columns = {k.lower().strip(): v for k, v in record.items()}
            value = columns.get("date") or columns.get("tradingdate")
            if not value:
                raise ValueError("Holiday CSV requires a Date column")
            text = value.strip()
            parsed = pd.to_datetime(text, format="%d-%b-%Y" if text[2:3] == "-" else "%Y-%m-%d")
            excluded.add(parsed.date())
    if not set(range(first.year, last.year + 1)).issubset({d.year for d in excluded}):
        raise ValueError("Provide a holiday list for each requested year")
    days = [str(ts.date()) for ts in pd.bdate_range(first, last) if ts.date() not in excluded]
    if not days:
        raise ValueError("No ordinary sessions")
    with output.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(days) + "\n")


def slots(day):
    return pd.date_range(opening(day), periods=72, freq=STEP)


def plan(calendar, symbols, clock, history=None, models=False, trial_mode=None):
    dates = read_calendar(calendar)
    warmup = read_calendar(history) if history else []
    if opening(dates[0]) < clock or (warmup and warmup[-1] >= str(clock.date())):
        raise ValueError("Initialize before the first session with past warm-up dates only")
    instruments = {}
    for pair in symbols:
        symbol, token = pair.split("=")
        if not re.fullmatch("[A-Z0-9&-]{1,24}", symbol) or symbol in instruments:
            raise ValueError("Unique NSE symbols required")
        instruments[symbol] = token
    if not 1 <= len(instruments) <= 5:
        raise ValueError("Use one to five instruments per service")
    AngelFeed(instruments)
    config = dict(dates=dates, history=warmup, instruments=instruments, models=models)
    if trial_mode is not None:
        if trial_mode not in BacktestEngine.ALL_MODES:
            raise ValueError("Unknown paper strategy")
        settings_for(config)
        config["trial_mode"] = trial_mode
    return dict(config, code=fingerprint(config))


def fingerprint(config):
    # Include the strategy defaults and runtime overrides, never broker credentials.
    live_policy = policy(get_settings(), "CASH")
    defaults = policy(Settings(_env_file=None), "CASH")
    fields = {k: v for k, v in config.items() if k != "code"}
    return sha256(encode([fields, live_policy, defaults]).encode()).hexdigest()


def create(directory, config):
    directory.mkdir(parents=True, exist_ok=False)
    if config.get("trial_mode"):
        initialize_trial(directory, config)
    with closing(sqlite3.connect(directory / "observations.sqlite")) as db, db:
        db.execute("CREATE TABLE config (body TEXT NOT NULL)")
        db.execute("INSERT INTO config VALUES (?)", (encode(config),))
        db.execute(
            "CREATE TABLE bars (stamp TEXT, symbol TEXT, kind TEXT, payload TEXT, "
            "PRIMARY KEY(stamp,symbol))"
        )
        db.execute("CREATE TABLE alerts (id INTEGER PRIMARY KEY, stamp TEXT, reason TEXT)")
    atomic_write(
        directory / "health.json",
        encode(
            dict(state="initialized, worker not started", paper_only=True, timestamp=now().isoformat())
        ),
    )


def load(db):
    config = json.loads(db.execute("SELECT body FROM config").fetchone()[0])
    if config["code"] != fingerprint(config):
        raise ValueError("Application or plan changed. Start a fresh observation directory")
    if min(config["dates"] + config["history"]) < FIRST_ALLOWED:
        raise ValueError("Only post-reserve sessions are allowed")
    return config


class Collector:
    def __init__(self, directory, db, config, feed, clock=now):
        self.directory = directory
        self.db = db
        self.config = config
        self.feed = feed
        self.clock = clock
        self.failures = 0
        self.last_status = None
        self.last_write = 0.0
        self.seen = set(db.execute("SELECT stamp,symbol FROM bars"))
        self.pending = [
            (stamp, s)
            for d in config["dates"]
            for stamp in slots(d)
            for s in config["instruments"]
            if (stamp.isoformat(), s) not in self.seen
        ]
        self.history = [
            (d, s)
            for d in config["history"]
            for s in config["instruments"]
            if not all((t.isoformat(), s) in self.seen for t in slots(d))
        ]
        if db.execute("SELECT 1 FROM bars WHERE kind!='warmup' LIMIT 1").fetchone():
            self.history.clear()
        self.retry_at = 0.0

    def health(self, state, alert=False):
        stamp = self.clock().isoformat()
        if alert and self.last_status != state:
            with self.db:
                self.db.execute("INSERT INTO alerts(stamp,reason) VALUES (?,?)", (stamp, state))
        if state != self.last_status or time.monotonic() - self.last_write >= 10:
            status = dict(
                timestamp=stamp,
                state=state,
                paper_only=True,
                failures=self.failures,
                missing_or_future=len(self.pending),
                remaining_history=len(self.history),
            )
            atomic_write(self.directory / "health.json", encode(status))
            self.last_write = time.monotonic()
        self.last_status = state

    def store(self, rows, kind, receipt=None):
        batch = []
        for row in rows:
            key = row["timestamp"], row["symbol"]
            if key not in self.seen:
                payload = dict(row, received=(receipt or self.clock()).isoformat())
                batch.append((*key, kind, encode(payload)))
        with self.db:
            self.db.executemany("INSERT INTO bars VALUES (?,?,?,?)", batch)
        self.seen.update((r[0], r[1]) for r in batch)

    def process(self):
        if (self.directory / "PAUSE").exists():
            self.feed.close()
            self.health("paused", True)
            return 2
        if not self.pending:
            self.feed.close()
            self.health("calendar complete")
            return None
        stamp, symbol = self.pending[0]
        current = self.clock()
        cutoff = stamp + STEP
        if current > cutoff + TIMEOUT:
            # Missing contemporaneous quotes cannot be recreated after a restart.
            old = [
                (t, s)
                for t, s in self.pending
                if t.date() == stamp.date() and current > t + STEP + TIMEOUT
            ]
            missing = [dict(symbol=s, timestamp=t.isoformat()) for t, s in old]
            self.store(missing, "missed")
            self.pending = self.pending[len(old) :]
            self.health("missed capture deadline", True)
            return 0
        if self.history and current < opening(str(stamp.date())) - pd.Timedelta(minutes=1):
            day, name = self.history[0]
            if not self.feed.jwt:
                self.feed.open()
            grid = slots(day)
            values = self.feed.candles(name, grid[0], grid[-1])
            if set(values) != set(grid):
                raise FeedError("Incomplete warm-up")
            self.store(values.values(), "warmup")
            self.history.pop(0)
            self.health("warmup")
            return 0
        if current < opening(str(stamp.date())) - pd.Timedelta(seconds=45):
            self.feed.close()
            self.health("waiting for session")
            return min(10.0, max(1.0, (opening(str(stamp.date())) - current).total_seconds() - 45))
        if self.history:
            self.history.clear()
            self.health("warmup incomplete", True)
        self.feed.pump()
        current = self.clock()
        if current < cutoff + pd.Timedelta(seconds=1):
            self.health("receiving")
            return 0
        if time.monotonic() < self.retry_at:
            return 0
        try:
            row = self.feed.completed(symbol, stamp, self.clock)
            if (
                row.get("symbol") != symbol
                or row.get("timestamp") != stamp.isoformat()
                or not row.get("quote_time")
            ):
                raise FeedError("Observation identity mismatch")
            receipt = self.clock()
            check_observation(row, stamp, receipt)
        except (FeedError, ValueError, KeyError, TypeError):
            self.retry_at = time.monotonic() + 1
            self.health("waiting for closed candle and fresh quote", True)
            # Allow other symbols to meet the same deadline.
            self.pending.pop(0)
            i = 0
            while i < len(self.pending) and self.pending[i][0] == stamp:
                i += 1
            self.pending.insert(i, (stamp, symbol))
            return 0
        self.store([row], "observed", receipt)
        self.pending.pop(0)
        self.failures = 0
        self.health("recorded")
        return 0

    def tick(self):
        try:
            return self.process()
        except LoginError:
            self.feed.close()
            (self.directory / "PAUSE").touch()
            self.health("authentication paused", True)
            return 2
        except FeedError:
            self.feed.close()
            self.failures += 1
            self.health("feed unavailable", True)
            return min(60, 2 ** min(self.failures, 6))


def process_portfolios(directory, done, clock=now):
    from app.paper_alerts import Alerts
    from app.paper_portfolio import Fleet
    from app.session_dashboard import update
    from app.session_review import daily

    with closing(sqlite3.connect(directory / "observations.sqlite", timeout=15)) as db:
        config = load(db)
        fleet = Fleet(db, config, clock)
        alerts = Alerts(db, directory)
        if config["models"]:
            try:
                import torch

                torch.set_num_threads(min(8, torch.get_num_threads()))
            except ImportError:
                fleet.signals.unavailable.update(("chronos", "timesfm"))
            for name in ("chronos", "timesfm"):
                if name in fleet.signals.unavailable or not getattr(fleet.signals, name).load_model():
                    alerts.record(f"Local forecast model unavailable: {name}")
                    fleet.signals.unavailable.add(name)
        refreshed = 0.0
        reviewed = None
        while True:
            final = done.is_set()
            changed = fleet.scan(halt=(directory / "HALT").exists())
            if (
                fleet.last[:10] in config["dates"]
                and fleet.last[11:16] == "15:10"
                and reviewed != fleet.last
            ):
                report = daily(directory, fleet, fleet.last[:10])
                if report.get("paused"):
                    alerts.record("Daily reconciliation requires review")
                elif any(item["status"] == "RETAIN_FROZEN" for item in report["symbols"].values()):
                    alerts.record("Review experimental results before any model change")
                reviewed = fleet.last
                changed = True
            if (directory / "health.json").is_file() and (
                changed or final or time.monotonic() - refreshed >= 10
            ):
                update(directory, fleet)
                alerts.flush()
                refreshed = time.monotonic()
            if final:
                return
            done.wait(0.5)


def serve(directory):
    if not (directory / "observations.sqlite").is_file():
        raise ValueError("Initialize first")
    with (
        closing(sqlite3.connect(directory / "collector.lock.sqlite", timeout=0)) as lease,
        closing(sqlite3.connect(directory / "observations.sqlite")) as db,
    ):
        lease.execute("BEGIN EXCLUSIVE")
        config = load(db)
        feed = AngelFeed(config["instruments"])
        worker = Collector(directory, db, config, feed)
        done = Event()
        trial_done = Event()
        with ThreadPoolExecutor(max_workers=2) as executor:
            analysis = executor.submit(process_portfolios, directory, done)
            trial = (
                executor.submit(follow_trial, directory, config, trial_done)
                if config.get("trial_mode")
                else None
            )
            try:
                while not analysis.done():
                    if trial and trial.done():
                        trial.result()
                    delay = worker.tick()
                    if delay is None:
                        break
                    if delay:
                        time.sleep(delay)
            finally:
                feed.close()
                trial_done.set()
                try:
                    # Flush trial reports and alerts before the final dashboard write.
                    if trial:
                        trial.result()
                finally:
                    done.set()
            analysis.result()


def supervise(directory, launch=subprocess.run, sleep=time.sleep):
    """Restart failed workers with bounded backoff. SQLite owns the worker lease."""
    if not (directory / "observations.sqlite").is_file():
        raise ValueError("Initialize first")
    with closing(sqlite3.connect(directory / "supervisor.lock.sqlite", timeout=0)) as lease:
        lease.execute("BEGIN EXCLUSIVE")
        failures = 0
        while True:
            started = time.monotonic()
            result = launch([sys.executable, "-m", "app.paper_service", "start", str(directory)])
            if result.returncode == 0:
                return
            failures = 1 if time.monotonic() - started > 300 else failures + 1
            atomic_write(
                directory / "health.json",
                encode(
                    dict(
                        timestamp=now().isoformat(),
                        state="worker exited",
                        paper_only=True,
                        failures=failures,
                    )
                ),
            )
            if failures >= 5:
                raise RuntimeError("Repeated worker failures require manual review")
            sleep(2**failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["calendar", "init", "start", "watch", "pause", "resume", "halt", "status"]
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("--calendar", type=Path)
    parser.add_argument("--holidays", type=Path)
    parser.add_argument("--from-date")
    parser.add_argument("--to-date")
    parser.add_argument("--history", type=Path)
    parser.add_argument("--instrument", action="append")
    parser.add_argument(
        "--trial-mode",
        choices=BacktestEngine.ALL_MODES,
        help="At initialization, bind an independent trial for SYMBOL and SYMBOL_TOKEN",
    )
    parser.add_argument(
        "--models", action="store_true", help="Evaluate locally pinned models in paper accounts"
    )
    args = parser.parse_args()
    if args.trial_mode and args.action != "init":
        parser.error("--trial-mode must be frozen during init")
    directory = args.directory
    if args.action == "calendar":
        if not all((args.holidays, args.from_date, args.to_date)):
            parser.error("Provide --holidays, --from-date and --to-date")
        build_calendar(args.holidays, args.from_date, args.to_date, directory)
    elif args.action == "init":
        if not args.calendar or not args.instrument:
            parser.error("Supply --calendar and --instrument SYMBOL=TOKEN")
        create(
            directory,
            plan(args.calendar, args.instrument, now(), args.history, args.models, args.trial_mode),
        )
    elif args.action == "watch":
        supervise(directory)
    elif args.action == "start":
        serve(directory)
    elif args.action == "pause":
        (directory / "PAUSE").touch()
    elif args.action == "resume":
        (directory / "PAUSE").unlink(missing_ok=True)
    elif args.action == "halt":
        (directory / "HALT").touch()
    else:
        health = json.loads((directory / "health.json").read_text())
        health["pause_requested"] = (directory / "PAUSE").exists()
        health["halt_requested"] = (directory / "HALT").exists()
        health["stale"] = (now() - pd.Timestamp(health["timestamp"])).total_seconds() > 45
        print(encode(health))


if __name__ == "__main__":
    main()

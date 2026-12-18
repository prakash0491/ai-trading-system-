"""Durable, replayable paper events. No authentication, order transport or polling."""
from dataclasses import asdict
import json
import math
import sqlite3
from types import SimpleNamespace

import pandas as pd
from app.trading.paper_trader import PaperTrader
from app.strategy.signal_engine import SignalResult
from app.risk.risk_engine import RiskEngine


def encode(data):
    def native(value):
        if hasattr(value, "item"):
            return value.item()
        raise TypeError(type(value).__name__)
    return json.dumps(data, sort_keys=True, allow_nan=False, default=native)


class Journal:
    """Commit the entire event before applying it. Any error requires recovery."""
    def __init__(self, path, settings, fees, mode):
        self.db = sqlite3.connect(path)
        self.book = PaperTrader(RiskEngine(settings), fees)
        self.failed = True
        self.count = 0
        self.bars = []
        try:
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
            config = settings.model_dump(mode="json", exclude={k for k in type(settings).model_fields
                                                              if k.startswith("ANGEL_")})
            header = encode(dict(version=1, settings=config, fees=asdict(fees), mode=mode))
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO events VALUES (0, ?)", (header,))
            for n, payload in self.db.execute("SELECT id,payload FROM events ORDER BY id"):
                if n == 0:
                    if payload != header:
                        raise ValueError("Journal configuration changed")
                else:
                    if n != self.count+1:
                        raise ValueError("Missing journal event")
                    self._apply(json.loads(payload))
                    self.count = n
            self.failed = False
        except Exception:
            self.db.close()
            raise

    def _apply(self, event):
        if "note" in event:
            self.book.log(pd.Timestamp(event["when"]), event["action"], event["note"])
        elif "bar" in event:
            self.bars.append(event)
            self.book.on_bar(pd.Timestamp(event["start"]).tz_convert("Asia/Kolkata"),
                             SimpleNamespace(**event["bar"]))
        elif "signal" in event:
            self.book.queue(SignalResult(**event["signal"]))
        else:
            self.book.halt(pd.Timestamp(event["halt"]))

    def _commit(self, event):
        if self.failed:
            raise RuntimeError("Journal needs recovery")
        self.failed = True
        payload = encode(event)
        with self.db:
            self.db.execute("INSERT INTO events VALUES (?,?)", (self.count+1, payload))
            self._apply(json.loads(payload))
        self.count += 1
        self.failed = False

    def note(self, when, action, reason):
        self._commit(dict(when=when.isoformat(), action=action, note=reason))

    @staticmethod
    def event(when, bar):
        if when.tzinfo is None:
            raise ValueError("Timezone required")
        values = {k: float(getattr(bar, k)) for k in ("open","high","low","close","volume")}
        if not all(math.isfinite(x) for x in values.values()):
            raise ValueError("Invalid paper bar")
        return dict(start=when.isoformat(), bar=values)

    def bar(self, when, bar):
        self._commit(self.event(when, bar))

    def signal(self, signal):
        data = asdict(signal)
        # Retain only the execution input. Derived features can be NaN during warm-up.
        data["technical_indicators"] = {key: signal.technical_indicators[key]
                                        for key in ("atr", "volume") if key in signal.technical_indicators}
        self._commit(dict(signal=data))

    def halt(self, when):
        self._commit(dict(halt=when.isoformat()))

    def close(self):
        self.db.close()

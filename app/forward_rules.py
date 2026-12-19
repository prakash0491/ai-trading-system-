"""Shared timing rules for newly received five-minute paper observations."""

import math
import pandas as pd

STEP = pd.Timedelta(minutes=5)
ENTRY_DELAY = 1
STRESS_DELAY = ENTRY_DELAY + 1
MAX_AGE_SECONDS = 30
MAX_QUOTE_SECONDS = 10
MAX_SPREAD_BP = 10
MAX_LATENCY_MS = 5000
FIRST_ALLOWED = "2026-11-14"


def check_observation(row, stamp, arrival):
    """Validate the receipt and the quote separately, before a paper decision."""
    cutoff = stamp + STEP
    o, h, low, c, volume = (float(row[k]) for k in ("open", "high", "low", "close", "volume"))
    if (
        not all(map(math.isfinite, (o, h, low, c, volume)))
        or not 0 < low <= min(o, c) <= max(o, c) <= h
        or volume <= 0
    ):
        raise ValueError("Invalid forward candle")
    if (
        pd.isna(stamp)
        or stamp.tzinfo is None
        or pd.isna(arrival)
        or arrival.tzinfo is None
        or stamp.floor("5min") != stamp
        or not 0 <= (arrival - cutoff).total_seconds() <= MAX_AGE_SECONDS
    ):
        raise ValueError("Outside forward observation window")
    if "quote_time" in row:
        quote = pd.Timestamp(row["quote_time"])
        if (
            pd.isna(quote)
            or quote.tzinfo is None
            or quote < cutoff
            or not 0 <= (arrival - quote).total_seconds() <= MAX_QUOTE_SECONDS
        ):
            raise ValueError("Missing, stale or future quote")
    bid, ask = float(row["bid"]), float(row["ask"])
    if not (math.isfinite(ask) and 0 < bid <= ask):
        raise ValueError("Invalid quoted spread")
    return 20000 * (ask - bid) / (ask + bid)

"""Offline chronological diagnostics. Never promote or optimize a strategy."""
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from app.backtesting.data_loader import HistoricalDataLoader
from app.backtesting.engine import BacktestEngine
from app.economics import money


def interval(values, block=5, seed=42):
    """Circular moving-block bootstrap of the mean. Sessions are the sampling unit."""
    if block < 1:
        raise ValueError("Invalid block size")
    n = len(values)
    if n < 6*block:
        return None
    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(20):
        starts = rng.integers(0, n, size=(100, (n+block-1)//block))
        idx = (starts[..., None] + np.arange(block)) % n
        means.extend(data[idx.reshape(100, -1)[:, :n]].mean(axis=1))
    return np.quantile(means, [.025, .975]).tolist()


def daily(result):
    closes = {e["timestamp"][:10]: e["equity"] for e in result.equity_curve}
    prev = result.config.initial_capital
    by_day = {}
    for date, close in closes.items():
        by_day[date] = money(close-prev)
        prev = close
    return by_day


def forecast_quality(records, closes, minutes):
    """Score forecast timestamps only after the replay. Never feed outcomes to models."""
    groups = defaultdict(list)
    for r in records:
        cutoff = pd.Timestamp(r["cutoff"])
        end = cutoff + pd.Timedelta(minutes=minutes*(r["horizon"]-1))
        if end not in closes.index or end.date() != cutoff.date():
            continue
        actual = float(closes.loc[end])
        groups[r["model"]].append((abs(actual-r["q50"]), abs(actual-r["last"]),
            r["q10"] <= actual <= r["q90"],
            np.sign(actual-r["last"]) == np.sign(r["q50"]-r["last"])))
    return {key: dict(n=len(rows), **dict(zip(
        ("mae","last_price_mae","interval_coverage","direction_accuracy"),
        np.mean(rows, axis=0).tolist()))) for key,rows in groups.items()}


def diagnostics(result, reference):
    days = daily(result)
    if days.keys() != reference.keys():
        raise ValueError("Compare identical sessions")
    pnl = list(days.values())
    monthly = defaultdict(float)
    weekly = defaultdict(float)
    for day, value in days.items():
        monthly[day[:7]] += value
        weekly[pd.Timestamp(day).strftime("%G-W%V")] += value
    trades = result.trades
    worst_streak = consecutive = 0
    for trade in trades:
        consecutive = consecutive + 1 if trade.pnl < 0 else 0
        worst_streak = max(worst_streak, consecutive)
    alerts = [e for e in result.decisions if e["action"] == "ALERT"]
    return dict(sessions=len(days), trades=len(trades), flat_days=pnl.count(0),
                net=money(sum(pnl)), realized_net=result.metrics.net_pnl,
                fees=result.metrics.total_costs, max_drawdown_pct=result.metrics.max_drawdown_pct,
                worst_day=min(pnl), worst_week=money(min(weekly.values())),
                longest_losing_streak=worst_streak, median_month=money(np.median(list(monthly.values()))),
                positive_months=sum(v > 0 for v in monthly.values()), months=len(monthly),
                net_without_best_day=money(sum(pnl)-max(pnl)),
                daily_mean=float(np.mean(pnl)), daily_mean_ci95=interval(pnl),
                improvement_ci95=interval([v-reference[d] for d,v in days.items()]),
                skipped=Counter(e["reason"] for e in result.decisions if e["action"] == "SKIP"),
                alerts=len(alerts), unresolved=result.unresolved, locked=result.risk["locked"])


def report(engine, frame, calendar, history, window, holdout, candidate=None):
    """Fixed rules only. Reserve last holdout sessions, never use them for selection."""
    days = sorted(calendar)
    if min(history, window, holdout) < 1 or len(days) < history+window+holdout:
        raise ValueError("Insufficient distinct sessions")
    if candidate is not None and candidate not in engine.ALL_MODES:
        raise ValueError("Unknown frozen candidate")
    if frame.index.tz is None or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Ordered unique timezone-aware inputs required")
    frame = frame.tz_convert("Asia/Kolkata")
    if set(frame.index.strftime("%Y-%m-%d")) != set(days):
        raise ValueError("Calendar and supplied dates differ")
    s = engine.settings
    minutes = {"ONE_MINUTE":1, "FIVE_MINUTE":5, "FIFTEEN_MINUTE":15}[s.TIMEFRAME]
    days_used = days if candidate else days[:-holdout]
    data = frame[frame.index.strftime("%Y-%m-%d").isin(days_used)]
    for day, group in data.groupby(data.index.strftime("%Y-%m-%d")):
        expected = pd.date_range(day+" "+s.MARKET_OPEN, day+" "+s.MARKET_CLOSE,
                                 freq=f"{minutes}min", inclusive="left", tz="Asia/Kolkata")
        if not expected.isin(group.index).all():
            raise ValueError("Incomplete session "+day)
    if candidate:
        ranges = [(len(days)-holdout, len(days))]
        strategies = dict.fromkeys(("CASH", "TECHNICAL", candidate))
    else:
        ranges = [(i, min(i+window, len(days_used))) for i in range(history,len(days_used),window)]
        strategies = dict.fromkeys(engine.ALL_MODES)
    modes = {k:k for k in strategies}
    if history * len(expected) < max(s.CHRONOS_CONTEXT_LENGTH, s.TIMESFM_CONTEXT_LENGTH):
        raise ValueError("Insufficient pre-evaluation context")
    original = engine.fees
    output = []
    try:
        for begin, stop in ranges:
            subset = data[data.index.strftime("%Y-%m-%d") <= days[stop-1]]
            fold = dict(first=days[begin], last=days[stop-1])
            for case, delay in (("base", 0), ("stress", 1)):
                engine.fees = replace(original, slippage_percent=original.slippage_percent*(1+delay))
                results = engine.run_modes(subset, modes, evaluate_from=pd.Timestamp(days[begin]).date(),
                                           sessions=calendar, delay_bars=delay)
                reference = daily(results["TECHNICAL"])
                if list(reference) != days[begin:stop]:
                    raise ValueError("Unexpected evaluation coverage")
                fold[case] = {name: diagnostics(r, reference) for name,r in results.items()}
                for name, r in results.items():
                    fold[case][name]["forecast_quality"] = forecast_quality(
                        r.forecasts, subset.close, minutes)
            for mode, base in fold["base"].items():
                stress = fold["stress"][mode]
                if any(x["alerts"] or x["unresolved"] or x["locked"] for x in (base,stress)):
                    status = "INVALID_OR_HALTED"
                elif not base["trades"]:
                    status = "NO_TRADES"
                elif (min(base["net"], stress["net"], base["net_without_best_day"]) <= 0
                      or max(base["max_drawdown_pct"], stress["max_drawdown_pct"]) >= 3):
                    status = "REJECT"
                elif not base["daily_mean_ci95"] or base["daily_mean_ci95"][0] <= 0:
                    status = "INCONCLUSIVE"
                elif mode != "TECHNICAL" and base["improvement_ci95"][0] <= 0:
                    status = "NO_INCREMENTAL_EVIDENCE"
                else:
                    status = "PAPER_REVIEW_ONLY"
                base["status"] = status
            output.append(fold)
    finally:
        engine.fees = original
    return dict(scope="holdout" if candidate else "development", candidate=candidate,
                data_sha256=sha256(data.to_csv().encode()).hexdigest(),
                fees=asdict(original), history=history, window=window, holdout=holdout,
                model_revisions=[s.CHRONOS_REVISION,s.TIMESFM_REVISION], folds=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("calendar", type=Path, help="Verified ordinary session dates, one YYYY-MM-DD per line")
    parser.add_argument("output", type=Path)
    parser.add_argument("--history", type=int, default=252)
    parser.add_argument("--window", type=int, default=63)
    parser.add_argument("--holdout", type=int, default=126)
    parser.add_argument("--frozen-candidate", choices=BacktestEngine.ALL_MODES)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    days = set(args.calendar.read_text().splitlines())
    result = report(BacktestEngine(), HistoricalDataLoader().load_csv(args.csv), days,
                    args.history, args.window, args.holdout, args.frozen_candidate)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

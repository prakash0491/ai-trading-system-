"""Daily paper experiments using complete forward observations only."""

import json
from collections import defaultdict
from html import escape

import pandas as pd

from app.backtesting.research import interval
from app.config import Settings
from app.economics import money
from app.paper_dashboard import table
from app.paper_learning import MIN_HISTORY, LearningUnavailable, analyze, forecast_errors
from app.paper_monitor import atomic_write
from app.paper_service import slots
from app.paper_trial import frame
from app.trading.journal import encode


def assess(candidate, frozen, quality):
    if [x["date"] for x in candidate["daily"]] != [x["date"] for x in frozen["daily"]]:
        raise ValueError("Checkpoint evaluation dates differ")
    blockers = list(candidate["blockers"])
    intervals = {}
    for key in ("learned", "learned_stress"):
        gaps = [a[key] - b[key] for a, b in zip(candidate["daily"], frozen["daily"], strict=True)]
        bounds = interval(gaps) if gaps else None
        intervals[key] = bounds
        if not bounds or bounds[0] <= 0:
            blockers.append(key + " lacks incremental evidence over the frozen checkpoint")
    if any(row["drift"] for row in quality.values()):
        blockers.append("Model error drift")
    return dict(
        status="RETAIN_FROZEN" if blockers else "PAPER_REVIEW_ONLY",
        blockers=blockers,
        delta_daily_ci95=intervals,
        live_authorized=False,
    )


def observations(db, config, day):
    dates = [d for d in config["dates"] if d <= day]
    if day not in dates:
        raise ValueError("Unexpected review day")
    expected = [stamp.isoformat() for d in dates for stamp in slots(d)]
    data = defaultdict(list)
    for stamp, symbol, kind, payload in db.execute(
        "SELECT stamp,symbol,kind,payload FROM bars WHERE kind!='warmup' AND stamp<=? ORDER BY stamp",
        (expected[-1],),
    ):
        if kind != "observed":
            raise ValueError("Missing synchronized observations")
        row = json.loads(payload)
        if row["timestamp"] != stamp or row["symbol"] != symbol:
            raise ValueError("Observation metadata mismatch")
        data[symbol].append(
            dict(stamp=stamp, bar={k: row[k] for k in ("open", "high", "low", "close", "volume")})
        )
    for name in config["instruments"]:
        if [item["stamp"] for item in data[name]] != expected:
            raise ValueError("Incomplete observed session")
    forecasts = defaultdict(list)
    checks = db.execute("SELECT stamp,body FROM batches WHERE stamp<=? ORDER BY stamp", (expected[-1],))
    seen = []
    for stamp, body in checks:
        item = json.loads(body)
        if item["blocked"]:
            raise ValueError("Suspended observation stream")
        if any(balance["halted"] for balance in item["balances"]):
            raise ValueError("Suspended account requires reconciliation")
        if stamp[11:16] == "15:10" and any(
            balance["quantity"] or balance["pending"] for balance in item["balances"]
        ):
            raise ValueError("Unresolved end-of-session exposure")
        seen.append(stamp)
        for record in item["decisions"]:
            for model, q in record["forecasts"].items():
                forecasts[record["symbol"]].append(
                    dict(
                        model=f"{model} {record['minutes']}m",
                        cutoff=item["cutoff"],
                        horizon=12,
                        last=q["last"],
                        q10=q["lower"],
                        q50=q["median"],
                        q90=q["upper"],
                    )
                )
    if seen != expected:
        raise ValueError("Incomplete decision ledger")
    return {name: (frame(rows), forecasts[name]) for name, rows in data.items()}


def weekly(books):
    totals = defaultdict(lambda: dict(count=0, fees=0.0, net=0.0, slippage=0.0))
    for account in books:
        for trade in account.book.trades:
            week = pd.Timestamp(trade.exit_timestamp).strftime("%G-W%V")
            key = f"{week} {account.mode} {account.minutes}m ₹{account.initial}"
            group = totals[key]
            group["count"] += 1
            for field, value in [
                ("net", trade.pnl),
                ("fees", trade.transaction_costs),
                ("slippage", trade.slippage),
            ]:
                group[field] = money(group[field] + value)
    return dict(sorted(totals.items(), reverse=True))


def experiment(name, data, records):
    settings = Settings(
        _env_file=None,
        PAPER_TRADING=True,
        ENVIRONMENT="paper",
        SYMBOL=name,
        INITIAL_CAPITAL=100000,
        MAX_RISK_PER_TRADE=250,
        DAILY_LOSS_LIMIT=500,
    )
    candidate = analyze(data, settings)
    quality = forecast_errors(records, data)
    result = dict(quality=quality, adaptive=candidate, status="TRAINING")
    if candidate["sessions"] >= MIN_HISTORY:
        freeze = candidate["versions"][0]["through"]
        frozen = analyze(data, settings, freeze_after=freeze)
        result["frozen"] = dict(checkpoint=freeze, books=frozen["books"], daily=frozen["daily"])
        result.update(assess(candidate, frozen, quality))
    return result


def daily(directory, fleet, day):
    root = directory / "daily"
    root.mkdir(exist_ok=True)
    target = root / (day + ".json")
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))
    report = dict(day=day, paper_only=True, weekly=weekly(fleet.books), symbols={})
    try:
        samples = observations(fleet.db, fleet.config, day)
    except ValueError as error:
        report["paused"] = str(error)
    else:
        for name, (data, records) in samples.items():
            try:
                report["symbols"][name] = experiment(name, data, records)
            except LearningUnavailable as error:
                report["paused"] = f"{name} · {error}"
                report["symbols"].clear()
                break
    rows = []
    notes = []
    for name, result in report["symbols"].items():
        learner = result["adaptive"]
        book = learner["books"].get("learned", {})
        benchmark = result.get("frozen", {}).get("books", {}).get("learned", {})
        rows.append(
            [
                name,
                learner["sessions"],
                learner["evaluation_days"],
                book.get("trades"),
                book.get("net"),
                benchmark.get("net"),
                result["status"],
            ]
        )
        messages = result.get("blockers", []) + learner["suggestions"]
        notes.extend(f"<li>{escape(name)} · {escape(message)}</li>" for message in messages)
    page = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Daily paper review</title>',
        "<style>body{font:15px/1.6 system-ui;margin:4%;color:#17344a}th,td{padding:8px;text-align:right;border-bottom:1px solid #ddd}th{background:#eaf3fa}div{overflow:auto}</style>",
        f'<h1>Paper review · {day}</h1><a href="dashboard.html">Portfolio dashboard</a>',
        "<p>Independent ₹100,000 learning experiments use five-minute signals. The frozen comparison holds the first 20-session fit fixed.</p>",
        escape(report.get("paused", "")),
        table(["Stock", "Sessions", "Evaluated", "Trades", "Rolling ₹", "Frozen ₹", "Review"], rows),
        "<ul>",
        *notes,
        "</ul><h2>Weekly realized results</h2>",
        table(
            ["Week and account", "Trades", "Net ₹", "Fees ₹", "Slippage ₹"],
            [[k, v["count"], v["net"], v["fees"], v["slippage"]] for k, v in report["weekly"].items()],
        ),
        f'<a href="daily/{day}.json">Evidence and checkpoints</a></html>',
    ]
    atomic_write(directory / "review.html", "".join(page))
    atomic_write(target, encode(report))
    return report

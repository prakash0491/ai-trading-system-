"""Local, auto-refreshing view of the continuous paper service."""

import json
from dataclasses import asdict
from html import escape

from app.paper_dashboard import table
from app.paper_monitor import atomic_write
from app.trading.journal import encode


def summary(fleet):
    latest = []
    for item in fleet.latest:

        def move(key):
            forecast = item["forecasts"].get(key)
            return None if forecast is None else 100 * (forecast["median"] / forecast["last"] - 1)

        latest.append(
            [
                item["symbol"],
                item["minutes"],
                item["context"],
                move("chronos"),
                move("timesfm"),
                ", ".join(f"{key} {s['signal']} ({s['reason']})" for key, s in item["signals"].items())
                or "Warm-up",
            ]
        )
    books = []
    trades = []
    for account in fleet.books:
        row = account.summary()
        row["last_action"] = account.book.decisions[-1] if account.book.decisions else None
        books.append(row)
        for trade in account.book.trades:
            detail = asdict(trade)
            detail.pop("chronos_forecast", None)
            detail.pop("timesfm_forecast", None)
            trades.append(
                dict(detail, capital=account.initial, mode=account.mode, signal_minutes=account.minutes)
            )
    return dict(paper_only=True, as_of=fleet.last, books=books, trades=trades, signals=latest)


def render(state, health, alerts):
    label = escape(health.get("state", "Starting"))
    stamp = escape(health.get("timestamp", ""))
    bar = escape(state["as_of"] or "Waiting for first synchronized bar")
    html = [
        f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="refresh" content="15"><title>Paper portfolio monitor</title>
    <style>body{{margin:auto;max-width:1350px;padding:24px;background:#f4f6f8;color:#122c43;
    font:15px/1.5 system-ui}}header{{padding:24px;border-radius:14px;background:#112e46;color:white}}
    section{{background:white;padding:18px;border-radius:12px;margin:16px 0}}h1,h2{{margin:0 0 8px}}
    h2{{font-size:20px}}div{{overflow:auto;max-height:480px}}table{{width:100%;border-collapse:collapse;
    font-variant-numeric:tabular-nums;font-size:13px}}td,th{{text-align:right;border-bottom:1px solid #dae3ea;
    padding:9px;white-space:nowrap}}th{{position:sticky;top:0;background:#e5edf3}}td:first-child,th:first-child
    {{text-align:left}}tr:hover{{background:#edf9f5}}a{{color:#005b78}}strong{{color:#8b3822}}</style>
    <header><h1>NSE paper portfolio monitor</h1>{label} · Heartbeat {stamp}<br>
    Latest processed bar start · {bar}</header>
    <strong id="age" role="alert" data-time="{stamp}"></strong>
    <script>
    const health = document.getElementById('age');
    const age = Date.now() - Date.parse(health.dataset.time);
    if (!Number.isFinite(age) || age > 45000 || age < -5000)
        health.textContent = 'Heartbeat stale or clocks disagree. Check the worker before relying on this report.';
    </script>
    <section><h2>Operational alerts</h2>"""
    ]
    if alerts:
        html.append(table(["Time IST", "Condition"], alerts))
    else:
        html.append("No alerts recorded")
    html.append(
        "</section><section><h2>Independent paper portfolios</h2>"
        "<p>One account per signal interval, strategy and starting balance. Each account shares its limits across stocks. Amounts in ₹.</p>"
    )
    accounts = []
    for b in state["books"]:
        status = b["halted"] or ("Pending" if b["pending"] else "Open" if b["quantity"] else "Flat")
        action = b["last_action"]
        accounts.append(
            [
                b["mode"],
                b["minutes"],
                float(b["initial"]),
                b["equity"],
                b["net"],
                b["unrealized"],
                b["fees"],
                b["risk_budget"],
                b["dd"],
                b["wins"],
                b["trades"],
                b["symbol"],
                b["quantity"],
                status,
                action["reason"] if action else "—",
            ]
        )
    html.append(
        table(
            [
                "Strategy",
                "Min",
                "Start",
                "Equity",
                "Realized",
                "Open P&L",
                "Fees",
                "Risk left",
                "Max DD %",
                "Wins",
                "Trades",
                "Symbol",
                "Qty",
                "State",
                "Last event",
            ],
            accounts,
        )
    )
    html.append("</section><section><h2>Latest closed signals</h2>")
    html.append(table(["Stock", "Min", "Bars", "Chronos %", "TimesFM %", "Decision"], state["signals"]))
    html.append("</section><section><h2>Recent simulated exits</h2>")
    fields = (
        "exit_timestamp",
        "symbol",
        "mode",
        "signal_minutes",
        "capital",
        "quantity",
        "exit_reason",
        "pnl",
        "transaction_costs",
    )
    trades = sorted(state["trades"], key=lambda t: t["exit_timestamp"], reverse=True)
    html.append(
        table(
            ["Exit", "Stock", "Strategy", "Min", "Capital", "Qty", "Reason", "Net", "Fees"],
            [[t[k] for k in fields] for t in trades[:50]],
        )
    )
    html.append(
        '</section><a href="portfolios.json">Portfolio and trade details</a> · '
        '<a href="health.json">Collector heartbeat</a>'
    )
    if state.get("review"):
        html.append(' · <a href="review.html">Latest daily and weekly review</a>')
    if state.get("trial"):
        html.append(' · <a href="trial/reports/latest.html">Independent frozen trial</a>')
    html.append("</html>")
    return "".join(html)


def update(directory, fleet):
    state = summary(fleet)
    state["review"] = (directory / "review.html").exists()
    state["trial"] = (directory / "trial" / "reports" / "latest.html").exists()
    health = json.loads((directory / "health.json").read_text(encoding="utf-8"))
    alerts = fleet.db.execute("SELECT stamp,reason FROM alerts ORDER BY id DESC LIMIT 15").fetchall()
    atomic_write(directory / "portfolios.json", encode(state))
    atomic_write(directory / "dashboard.html", render(state, health, alerts))

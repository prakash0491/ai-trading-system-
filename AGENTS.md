# AI trading system handoff

## Scope and invariants

This checkout is a Python research system for simulated NSE cash-equity trading. Work on the trading repository and check the branch, working tree and recent commits before editing. Read README.md, PAPER_LEARNING.md and research/phase6/EXTENDED.md for the workflows. Keep this guide current when implementation, verification, approvals or remaining work change.

- Strictly paper only. Keep the paper setting enforced, with long-only positions, risk checks and simulated fills. Keep broker execution, real-money orders, automatic promotion and automatic scaling disabled. Tests and local replay need no credentials. Never start authenticated data collection or send external alerts without user approval.
- The user paused the five-stock foundation-model replay and deferred further historical testing. Resume it only on request. Keep the 126-session holdout from 14 May through 13 November 2026 sealed. Never train, score, select rules or inspect performance on those dates. A separate user decision and a frozen qualifying candidate are required before a final evaluation.
- Keep credentials, .env files, logs, database journals, downloaded market histories, forecasts, model weights and generated reports out of Git. Use ignored paper-output/ and .paper-models/ directories. Run data-dependent scripts with an isolated working directory under paper-output/ and the checkout on PYTHONPATH. Keep local weights offline and check the pinned revisions and input provenance before reusing any inference cache.
- Inspect git diff and the entire staged file list, including sizes and possible secrets, before committing. Stage only intended source, docs and tests. Report local commits and outstanding verification separately from any remote action.

## Current implementation

The plan covers Phase 0 through Phase 8. Phases 0–5 provide feasibility checks, local model contracts, chronological replay, candle validation, a shared paper execution engine, risk controls and durable event replay. Use app/economics.py, app/trading/paper_trader.py, app/risk/risk_engine.py and app/backtesting/engine.py for common behavior.

**Phase 6** uses chronological development windows and a reserved final sample. The first RELIANCE comparison ran on 125 development days, with 252 earlier sessions as history. Every active strategy lost after modeled costs in both development windows. The expanded comparison ran 190 scenarios on 101 common sessions through 8 April 2026 for RELIANCE, HDFCBANK, ICICIBANK, INFY and TCS. No simple rule was profitable in both base subperiods and under aggregate stress. These runs used illustrative ₹100,000 paper accounts with ₹250 and ₹500 caps. The ₹1,000 default is often infeasible.

The expanded Chronos-2 and TimesFM grid is incomplete. Eight RELIANCE forecast files are complete, HDFCBANK five-minute Chronos is partial, and ICICIBANK, INFY and TCS are pending. Both model adapters passed horizon smoke checks at 5, 15, 30 and 60 minutes. The partial cache is local only. On authorized resumption, use research/phase6/foundation_models.py with the original data and versions. Run compare_foundation.py against the simpler-model results only after all 40 forecast combinations and 160 strategy scenarios are complete. With regime=True the foundation script uses a strength threshold, while the simple models use EMA and volatility. Compare unfiltered rows directly and label filtered variants explicitly. Confirm the cache corresponds to the same pinned weights because the file keys cover candle data only.

**Phase 7** uses app/paper_trial.py to initialize, capture and review a frozen trial. Each arrival and its paper ledger events commit in one SQLite transaction. Preserve rollback journals, timestamp checks and the independent replay. Capture accepts an external stream of completed five-minute bars with contemporaneous bid/ask quotes via standard input. No formal forward trial has started and zero independent forward sessions have been counted. A changed application source hash or policy requires a new trial directory.

**7A–7D** are a separate continuous observation service documented in FORWARD_SERVICE.md. app/market_feed.py restricts REST calls to authentication, renewal and five-minute candles and subscribes to read-only depth snapshots. app/paper_service.py manages the calendar, leases, supervision, stale observations, pause and halt flags. app/paper_signals.py and app/paper_portfolio.py simulate one shared cash and risk budget per strategy, timeframe and starting balance across up to five stocks. Rebuild decisions from observations.sqlite using recorded forecasts and reconcile balances. Keep generated sessions under paper-output/. Use a new directory for changed code or policy. Never relabel this evidence as a qualifying formal trial.

**Phase 8** uses app/paper_monitor.py, app/paper_learning.py and app/paper_dashboard.py for operational review, model error and drift, cost attribution, repeated-loss flags and versioned shadow comparisons. The learner updates two ridge regressions after completed sessions. It evaluates prior checkpoints on later days. Keep the frozen paper strategy independent from the learner. Closed-trade flags and forecast bias estimates are advisory. A review result confers no authority to trade real funds.

**8A–8D** add app/session_dashboard.py, app/paper_alerts.py and app/session_review.py. Local reports, opt-in email counts and session-end learning stay separate from signal execution. Keep the first fitted checkpoint frozen for comparison with subsequent rolling fits. Require positive after-cost evidence under stress, adequate sample sizes and drift checks before human paper review. The service cannot promote an experiment or switch on real trading.

## Verification and next steps

Run the full suite from the checkout with the locked environment and pinned local models. Use the following PowerShell commands.

```powershell
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m pytest -q
git diff --check
git diff --cached --check
```

Install the optional requirements-feed.txt packages for full coverage. The complete offline suite passed 224 tests, including 51 new checks with synthetic feeds and mocked transports. The simulation processed 144 observations from two symbols, reconciled 72 batches after restart and tested a separate 22-session rolling versus frozen experiment. An offline CLI check exercised calendar generation, initialization, pause, halt, resume and status. No service was activated. No broker login, external email, exchange calendar validation, actual feed latency check or independent forward observation was performed. Before sustained paper monitoring, verify the calendar and tokens, supervise a read-only feed smoke test, compare candles and depth against the source and measure decision latency and recovery for the selected watchlist. Verify any external notifications separately if requested.

The prior 125-day RELIANCE development check had 20 initial training days, 105 evaluation days, 106 checkpoints and one learned trade losing ₹87.34 after costs. The learned price error exceeded the last-price benchmark. Treat the result as exploratory. The reproducible check in research/run_learning_check.py reads only the original development rows. It expects the earlier local Phase 6 study. Historical and synthetic sessions never count as forward observations.

Remaining work includes completing the paused comparison when requested, validating point-in-time inputs and actual cost assumptions, investigating sparse eligibility and missed gains, and evaluating FinBERT only if verified publication and receipt times become available. Collect and reconcile at least 60 complete independent forward sessions for an authorized frozen trial. The shadow review needs 60 evaluation sessions after 20 training sessions, sufficient trades, positive uncertainty bounds and acceptable stressed drawdown. Investigate divergences, drift and unresolved exposure before further review. Any future authorization process remains separate from this paper-only system.

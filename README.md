# AI Trading System • paper research only

Replay **completed NSE cash-equity OHLCV bars** from a local CSV without credentials. All positions and fills are simulated. The paper engine has no broker order endpoint, leverage or short entry.

The optional [continuous paper monitor](FORWARD_SERVICE.md) adds a read-only Angel One feed, supervised collection, synchronized paper portfolios, a local dashboard and daily learning experiments. Only explicitly starting that feed needs market-data credentials. The historical replay, frozen trial and test suite remain separate.

No profitable strategy has been established. The two historical backtest_results JSON files in this repository are legacy synthetic examples with known accounting problems. Do not use them for comparisons.

## Local setup

The tested lock is for Python 3.12 on Windows x64. Run these commands from the repository in PowerShell. Skip environment creation if the local environment was prepared for you.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-paper.lock
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q -m "not model_loading"
.\.venv\Scripts\python.exe run_baseline_backtest_v2.py
```

The baseline is synthetic. With the example balance of ₹1,000, the loss budget of ₹2.50 is below the modeled minimum round-trip brokerage of ₹10. **No entries is the correct default outcome.** No credentials belong in a fixture or report. The CLI rejects PAPER_TRADING=false, production mode and unvalidated sentiment.

### Model tests

The runner loads local weights only. If missing, fetch the official config and safetensors for the pinned revisions once. The following optional setup uses the network. Keep the ignored .paper-models directory out of commits.

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download as get; from app.config import settings as s; [get(repo_id=m,revision=r,local_dir='.paper-models/'+r,allow_patterns=['config.json','model.safetensors']) for m,r in [(s.CHRONOS_MODEL,s.CHRONOS_REVISION),(s.TIMESFM_MODEL,s.TIMESFM_REVISION)]]"
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
.\.venv\Scripts\python.exe -m pytest -q
```

Model contract tests exercise real CPU inference and synthetic output arrays. Missing required forecasts block agreement entries. Check ALERT records even when the program finishes.

## Paper replay

Use one symbol per file. Verify the instrument, symbol setting, interval, trading dates and split adjustments before running. The default instrument label is RELIANCE. The CSV must have timestamp,open,high,low,close,volume and increasing, unique **bar start times**. Use ISO timestamps with offsets, for example 2024-01-15T09:15:00+05:30. Naive source timestamps are assumed IST. Provide complete five-minute ordinary sessions, with at least 512 past bars before evaluation. The simulation window is [09:15,15:15) IST, with a 15:00 exit objective. It is a research assumption. No live broker cutoff is inferred.

```powershell
New-Item -ItemType Directory -Force paper-output
.\.venv\Scripts\python.exe run.py bars.csv --mode CHRONOS_TIMESFM --output paper-output\replay.json
.\.venv\Scripts\python.exe run.py bars.csv --journal paper-output\trial.db --output paper-output\day1.json
```

Use a new report file each time. A finite replay liquidates remaining positions at the final tradable close when possible. A journal keeps open exposure and pending signals at the input boundary. To continue, append completed bars to the same CSV and rerun with the same journal and a new report path. The journal checks configuration and the exact processed prefix. Preserve it across restarts. Never edit a journal or reuse it after strategy or data revisions.

To halt the simulation, rerun with the same journal, a new report and --halt. This cancels pending entries and locks new entries. An open position remains unresolved until the next tradable bar. Inspect pending, unresolved, exposure, decisions, risk and equity_curve before accepting a report. If the file stops updating, this offline program cannot source a new quote or simulate a fill. There is no background process.

## Decision order and limits

1. Validate market data, align IST sessions, reject intraday gaps, and process existing exposure before signal generation.
2. Check warm-up, decision time, loss headroom and minimum fees. For ordinary replay a weekday filter is only a fallback. Research evaluation requires a verified list of sessions.
3. Compute causal indicators and each required forecast once per bar. Chronos requests q10, q50 and q90 directly. TimesFM uses columns 1, 5 and 9, with column 0 reserved for the mean. Signal strength is a heuristic, never a calibrated probability.
4. CASH stays flat. TECHNICAL uses EMA trend. CHRONOS_ONLY and TIMESFM_ONLY isolate directional inputs. CHRONOS_TIMESFM requires both models to forecast upside. CHRONOS_TIMESFM_TECHNICAL adds a technical veto. ATR provides common sizing inputs. FinBERT is disabled.
5. A close-based signal may first fill at the next bar open. Recheck affordability, estimated net upside and stressed downside there. Stops use 1.5 ATR and targets 3 ATR. Ambiguous bars take the adverse outcome. Gaps can lose more than the stop. Timeouts count actual holding bars.
6. One fully funded long position, at most two entries and two losing exits per session. Modeled limits are 0.25% per trade, 0.5% per day, 1% per week and 3% from peak equity, plus tighter absolute rupee limits where configured. A peak breach latches. These controls cannot guarantee maximum losses.
7. All engines use the same net trade ledger. Slippage is embedded in fills. Explicit charges are deducted once. Open positions are marked at estimated liquidation value. The historical simulation cap is 100 whole shares, at most 1% of the preceding completed bar volume and 90% of available capital.

## Chronological research

For ordinary sessions supply all expected dates, one YYYY-MM-DD per line, from a verified exchange calendar. The default report uses 252 initial sessions, 63-session evaluation windows and 126 reserved final sessions. All variants have fixed rules. Each evaluation window starts with fresh capital and earlier context. The script never optimizes parameters or promotes a strategy.

```powershell
.\.venv\Scripts\python.exe -m app.backtesting.research bars.csv sessions.txt paper-output\development.json
```

Leave the final dates untouched until one rule is pre-registered. Only then use --frozen-candidate MODE with a fresh report. This separation is procedural. The CLI cannot stop a researcher from repeatedly inspecting a holdout. Freeze data hashes, code, thresholds, costs and model revisions outside the report. Treat any potentially pretrained history as exploratory.

Inspect base and stressed outcomes (double slippage and one additional bar delay), no-trade days, drawdown, fees, worst day/week, outcome without best day, forecasts versus last price and paired daily differences against the technical rule. Bootstrap intervals use contiguous five-session blocks, 2,000 resamples and require at least 30 sessions. They are diagnostics, not proof of independence or tradability.

## Evidence still needed

- Confirm actual costs against contract notes and date-specific rates. [Brokerage reference](https://www.angelone.in/support/charges-and-cashbacks/brokerage-charges) and [exchange fee reference](https://www.angelone.in/exchange-transaction-charges). Per-side rounding, bid/ask, tax aggregation and tick schedule remain approximations.
- Supply licensed point-in-time data and calendar, including corporate actions and suspensions. Ordinary-session validation does not handle special sessions. Liquidity is approximated from bars. There is no order book, queue priority, real partial-fill matching or guaranteed stop execution.
- Confirm independence from pretraining data, run untouched historical evaluation, and collect at least 60 independent forward paper sessions with actual arrival times. Do not count replayed or synthetic days as forward sessions.
- Do not enable real orders. There is no live-release path on this branch.

# Forward paper learning

Run from the trading checkout with its offline Python environment. Each trial follows one symbol, one fixed strategy, a verified ordinary-session calendar and one immutable set of settings. The collector expects an external source of completed candles with contemporaneous bid and ask. It reads newline-delimited JSON from standard input. It has no order transport.

## Collect and inspect

For direct read-only collection, see the optional `--trial-mode` in [FORWARD_SERVICE.md](FORWARD_SERVICE.md). The standalone input below accepts a timezone-aware `quote_time` for the post-close quote. An omitted quote timestamp blocks qualification. Submit all 72 bars in sequence. New trial journals include the entry delay and require a fresh directory after source or policy changes.

The frozen trial, the rolling learner and its isolated opportunity labels allow one complete five-minute interval after signal cutoff before entry. Stress adds a second interval and doubles modeled slippage. The return forecast itself still targets one hour after signal cutoff. A session with no usable learning examples pauses training and preserves its trading report.

Provide a text file containing one future ordinary NSE trading date per line, in ascending YYYY-MM-DD order. Create the directory before the first 09:15 bar begins. The following example uses the observation-only cash control. Use a fresh trial directory for every settings, mode, model or code revision.

```powershell
$py = ".\.venv\Scripts\python.exe"
$dir = "paper-output\forward-observation"
& $py -m app.paper_trial init $dir --calendar ordinary-sessions.txt --mode CASH
& $py -m app.paper_trial capture $dir
```

Connect your read-only data producer to the capture command's standard input. Each record needs symbol, timestamp (timezone-aware five-minute bar start), open, high, low, close, volume, bid and ask. Run capture ahead of each market session. The collector timestamps arrivals on this computer. It expects bars within 30 seconds of closing, from the 09:15 start through 15:10 IST. It freezes the settings, fee schedule, model revisions and application source hash. Restarting capture reopens the same journal. A duplicate, missing intraday bar, stale input, changed policy or invalid quote fails the capture. Inspect errors before resuming. Spreads above 10 basis points, processing above five seconds, engine alerts and risk locks suspend the trial. An outstanding position needs another executable observation for its modeled exit.

After the final bar or a suspension, capture publishes a local dashboard under reports/latest.html, with dated HTML and JSON evidence alongside it. The report runs in the capture process and can take time to reconstruct the entire trial. Rebuild after an interrupted report or inspect an incomplete session with these commands.

```powershell
& $py -m app.paper_monitor $dir
& $py -m app.paper_monitor $dir --publish
```

To compare an earlier shadow checkpoint, add `--freeze-after YYYY-MM-DD` to the publish command using an existing training date. This reconstructs that date’s coefficients and holds them fixed on later days. The comparison writes a separate report and preserves latest.html. All models are rebuilt from stored observations. New versions can only influence subsequent shadow decisions. There is no automatic promotion or capital increase.

## How the feedback works

- Closed trades identify losses from adverse movement, gaps and costs. The monitor looks for recurring losses by entry period over the last 60 sessions. A flag needs at least 10 trades across five active days and a negative upper 95% block-bootstrap bound on daily net. At least 30 sessions are needed for the interval. Flags are calculated from prior days and reported with false positives on profitable trades. These describe the original trades without rerouting them.
- Recorded Chronos and TimesFM forecasts are scored after the target bar closes. The matched comparison subtracts mean signed error from 10–20 prior scored sessions, then measures corrected and original error. Drift is flagged if mean error over five scored sessions exceeds the previous 20-session mean by over 25%. Sparse forecasts can limit these diagnostics.
- A second, independent simulator labels each eligible cutoff with a hypothetical long using fresh starting capital, actual subsequent bars and the paper engine’s risk, cost, target and stop rules. Overlapping labels are for learning only. The position books carry their own cash and risk limits across days. A rejected size gets no net label. The default ₹1,000 balance can still learn price errors when sizing is infeasible.
- After 20 complete sessions, two ridge regressions fit the most recent 60 sessions or all available history if shorter. One estimates one-hour returns in basis points, the other after-cost rupees per isolated opportunity. Inputs use three-bar momentum, EMA difference, VWAP deviation, ATR, RSI, relative volume and time of day. Each new session is scored before its outcomes enter training. Only a positive net estimate can trigger a learned shadow entry. A separate EMA book provides the comparison. Both are simulated again with doubled slippage and one extra bar of delay.
- Readiness requires at least 60 evaluation sessions, 30 trades in each learned scenario, positive lower confidence bounds for base and stressed daily results, improvement over EMA, and drawdown below 3%. Confidence intervals use the existing five-session block bootstrap. All outcomes are advisory and paper-only. An incomplete, suspended or unreconciled stream pauses adaptation. Historical diagnostics never count as forward sessions.

In the dashboard, check both accepted losses and missed gains. A strategy can avoid many losing entries by trading very little. Check forecast error against the unchanged-price baseline and examine the full fee and slippage totals before interpreting that behavior.

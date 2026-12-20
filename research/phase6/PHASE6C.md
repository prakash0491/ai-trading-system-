# Phase 6C paper experiments

The replay uses the same clipped development inputs and Phase 7E execution assumptions as
the Phase 6B fee-buffer run. It verifies the reference ledger exactly for all unfiltered
scenarios before evaluating six independent changes. The stock list and four forecast
timeframes are unchanged. Cash, EMA and EMA gap remain reference controls. The original
holdout is sealed, Phase 7F is paused and these scripts run offline.

| Experiment | Rule |
| --- | --- |
| Forecast calibration | Keep positive signals only when the estimated up frequency exceeds 50% using at least 30 earlier observations in the same stock, model, timeframe and forecast-strength bucket. The estimate starts with five successes and five failures. |
| Market regime | Reject downtrend and high-volatility signals. The audit also reports sideways and rising regimes. |
| Entry | Require a nonnegative 15-minute return through the decision candle. |
| Exit | Cut the maximum holding period from 60 to 30 minutes. Keep existing stops, targets and the 60-minute forecast horizon. |
| Confirmation | Require positive agreement from the latest closed confirming timeframe. Use 15, 30, 60 and 30 minutes respectively for 5, 15, 30 and 60 minute signals. |
| Selection | Choose by earlier 30-session Phase 6B net P&L per trade with ten zero-profit observations added. Require five trades and a positive score. Otherwise stay in cash. |

All rules are exploratory. Calibrations and rankings update after the session. The
evaluation reports the earlier window through 6 February and the later window through
8 April. Both windows are development data that informed earlier research. Totals
combine separate model and stock accounts. Drawdown is the maximum reported for a
full-period scenario and can appear in both evaluation rows.

Run from a separate directory under paper-output with the current checkout on
PYTHONPATH and HF_HUB_OFFLINE=1. Use the same values for $repo, $py and $stage as
in PHASE6B.md.

```powershell
& $py -B "$repo/research/phase6/phase6c.py" $stage ../phase6b/forward_margin-trades.csv
if ($LASTEXITCODE) { throw "Phase 6C replay failed" }
& $py -B "$repo/research/phase6/phase6c_review.py"
```

The comparison summarizes traded scenarios. Paired results include cash outcomes,
per-stock differences, average P&L per trade and sensitivity to removing the
best profitable day. Regime summaries describe realized Phase 6B trades at
decision time. No policy updates are applied to the paper operator.

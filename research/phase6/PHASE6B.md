# Phase 6B development replay

These scripts run simulated accounts only. Use an isolated working directory under
paper-output/ with the locked environment and offline imports. Use only the clipped
Phase 6 study ending 2026-04-08, its frozen engine and the matching parent
next-trades.csv. Never point these scripts to an untrimmed archive. The original
CPU launcher and checkout agree on the Chronos and TimesFM pins. File hashes tie
forecasts to the completed study but cannot authenticate the weights independently.

From that empty directory in PowerShell, set $repo, $stage and $py to absolute
paths for the checkout, isolated study and locked Python. The original stages
require the frozen app first on PYTHONPATH for historical pricing and timing.
The later stages use the current checkout and the same completed forecasts.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONPATH = "$stage;$repo"
foreach ($name in @("audit", "isolate", "margin", "forward", "forward_margin")) {
    if ($name -eq "forward") { $env:PYTHONPATH = $repo }
    & $py -B "$repo/research/phase6/diagnose.py" $stage $name
    if ($LASTEXITCODE) { throw "Failed $name" }
}
& $py -B "$repo/research/phase6/compare_6b.py"
if ($LASTEXITCODE) { throw "Comparison failed" }
& $py -B "$repo/research/phase6/review_6b.py"
```

- Audit checks every original trade. Isolate splits the one-bar delay and doubled slippage.
- Margin requires positive modeled profit after two rounds of explicit charges at
  the signal close using slipped prices, capped forecast target, prior volume and
  the paper risk budget. This is a hypothetical safety margin. The actual fill still
  uses the standard check. Cash, EMA and EMA gap are unchanged controls.
- Forward and forward_margin are historical simulations using the Phase 7E tariff
  and one/two bars of delay. No forward sessions are credited.
- The comparison CSV sums five independent accounts. Paired CSV shows each stock.
  Regime true means strength for foundation models and EMA/volatility for others.
  Use false for direct comparisons. Decision files count events, not unique signals.
  The engine combines some fill rejections as cost, cash or risk. Review also
  reconciles buys and exits and measures sensitivity to excluding the best day.
  The split date is 6 February 2026. These diagnostics reuse development dates.
  No automatic rule changes, model promotion or evidence of future profits.

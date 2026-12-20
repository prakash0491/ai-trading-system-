# Phase 6D paper research

Run from a new directory under paper-output using the Phase 6B locked environment
and the current checkout on PYTHONPATH. Set HF_HUB_OFFLINE=1. Use only the clipped
Phase 6 study ending 8 April 2026 and the completed Phase 6C output.

```powershell
& $py -B "$repo/research/phase6/phase6d.py" $stage ../phase6c
if ($LASTEXITCODE) { throw "Phase 6D replay failed" }
```

The forecast experiments use the Phase 6C fee buffer, forward tariff and
one-bar or two-bar entry delay. The simple models are momentum, its sign-reversed
mean-reversion counterpart and frozen ridge. Combinations use forecasts from
the same cutoff and horizon. Two use equal weights. The agreement variant requires
both components to predict an increase and prices the opportunity using the
smaller forecast. The original cached forecasts are verified by file hash.

The existing Phase 8 learner runs once per stock with a 20-session warmup.
Its frozen and rolling checkpoints use the same features, limits and simulated
execution. Its net-profit model controls entry. It retains the learner's own
sizing and eligibility rules, including its EMA benchmark. Forecast ensembles
use the Phase 6C research sizing and fee buffer. Compare the learner directly
with its frozen and EMA controls when attributing changes to retraining.

The 101 evaluation sessions match Phase 6C. Base and stress have distinct
execution assumptions and can produce different trades. The early and late
windows are development samples. Results aggregate separate stock accounts.
The interval CSV gives 95% intervals from the existing daily block bootstrap
over the full evaluation period. All work is offline paper simulation.

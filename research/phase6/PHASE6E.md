# Phase 6E paper robustness study

Freeze the Phase 6C TimesFM confirmation rule and the Phase 6D Ridge and TimesFM
average and rolling learner. Test the two forecast strategies across all four
signal timeframes and the learner at its native five-minute interval. Scope is
the same five NSE stocks and 101 complete development sessions ending 8 April
2026. The learner uses 20 earlier warmup sessions and prior-session checkpoints.

| Case | Entry delay | Slippage per side |
| --- | ---: | ---: |
| Base | 5 minutes | 5 bps |
| Delay only | 10 minutes | 5 bps |
| Slippage only | 5 minutes | 10 bps |
| Combined stress | 10 minutes | 10 bps |
| Wider slippage | 10 minutes | 20 bps |

All cases use the Phase 7E modeled fee schedule. These are candle-based
simulations without historical bid and ask observations or broker contract
notes. The forecast strategies retain the Phase 6B fee buffer, which may
reject additional trades as slippage rises. The learner retains its own
eligibility, sizing and labels. Its books share the same base-trained
checkpoint and differ only in execution assumptions.

The replay verifies each baseline and combined-stress trade against Phase 6C
and 6D. It reports base and stressed results by stock and timeframe, with
early, late and full development windows, drawdown, best-day removal and
95% daily block-bootstrap intervals. Aggregate results sum separate stock
accounts. These development windows informed candidate selection.

From a new directory inside paper-output, use the current trading checkout
on PYTHONPATH and the locked offline Python environment. Use the isolated
Phase 6 study and completed Phase 6C and 6D outputs.

```powershell
$env:HF_HUB_OFFLINE = "1"
& $py -B "$repo/research/phase6/phase6e.py" $stage ../phase6c ../phase6d
```

Phase 7F is paused. The holdout is sealed. No operator or policy is changed.

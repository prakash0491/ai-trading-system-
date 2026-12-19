# Phase 6 expanded NSE paper research

Run from the study directory with the original trading checkout on PYTHONPATH and the locked paper environment. The scenario uses ₹100,000 paper capital with ₹250 per-trade and ₹500 daily caps. Each stock and strategy has its own simulated account. Summed stock results are comparisons across accounts.

The universe is RELIANCE, HDFCBANK, ICICIBANK, INFY and TCS. Minute input comes from the public Nifty 50 archive at revision fdad5c0686232eb49cf3f0036c575f67630bf744. RELIANCE uses that same archive here. The earlier Phase 6 study used a separate Upstox-derived archive. Data gaps are handled by selecting common complete sessions. Missing sessions are excluded without backfilling. The development period starts on 7 November 2025 and ends on 8 April 2026. The 126-session reserve from the initial study is untouched. The February 6 boundary in the tables is a reporting split. Each replay carries one account balance continuously.

## Research rules

- Cash and EMA controls use the original execution assumptions. The additional EMA control changes only the stop-gap sizing scenario from 0.1% to 0.5%. This changes quantity, while the simulator still fills gaps at the observed open subject to slippage. A larger gap can exceed either reserve.
- Drift extrapolates the six-bar percentage change over one hour, capped at the full six-bar change. Ridge regression uses trailing returns, range, volatility and EMA features, fitted on data before November 7. Training outcomes end within their own trading session. All model inputs use completed bars and the final target stays within the session.
- The optional regime filter requires the eight-bar EMA above the 20-bar EMA and volatility below the 80th percentile of the training observations. Thresholds remain fixed during evaluation.
- Signals at 5, 15, 30 and 60 minutes use a one-hour forecast horizon. The existing five-minute simulator governs entry, fees, position sizing, stop, target, 60-minute timeout and forced close. Each entry must pass its existing fee and cash checks using the forecast as an upper bound on the modeled payoff. Stressed fills use twice the adverse slippage and an additional five-minute delay.
- Forecast scoring uses every available in-session one-hour outcome, including times outside the engine entry window. Identical times are used for the last-price benchmark for each stock and interval. The forecast samples overlap and should not be interpreted as independent.
- Exchange reconciliation compares four sample dates to official NSE EQ reports. This is a limited spot check. The archive may incorporate corporate-action adjustments, and its minute bars cannot establish queue priority or executable prices.

## Files and reproduction

Run next.py and then next_report.py. The raw input CSVs are the pinned archive files named RELIANCE_minute.csv, HDFCBANK_minute.csv, ICICIBANK_minute.csv, INFY_minute.csv and TCS_minute.csv. Save them as RELIANCE.csv and SYMBOL-p6.csv for the other four symbols. sessions.txt comes from the initial Phase 6 study. The multi-DDMMYYYY.csv files contain the official daily reference rows.

The strategies CSV contains per-stock base and stressed simulations, fees, drawdown, subperiod results and block-bootstrap intervals. The comparison CSV aggregates strategy results across separate stock accounts. The quality and model-summary CSVs compare one-hour forecast error against the latest price. The trades CSV contains the fee-reconciled executions.

The earlier Chronos-2 and TimesFM results are in the original Phase 6 report. The expanded study compares the new models with cash, EMA and last price on identical inputs. Foundation-model replays across the full expanded grid and FinBERT remain separate work. FinBERT requires verified point-in-time news and receipt timestamps.

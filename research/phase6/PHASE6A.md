# Phase 6A development loss diagnosis

The completed Phase 6 comparison combined 350 scenarios and 5,074 simulated
trades over 101 matched NSE sessions from 7 November 2025 to 8 April 2026.
The five symbols were RELIANCE, HDFCBANK, ICICIBANK, INFY and TCS. Signal
intervals were 5, 15, 30 and 60 minutes. Cash and EMA controls ran at five minutes.

No stock and strategy combination was net positive under both execution
conditions. The 1,692 unfiltered base trades lost INR 113,820.88 across
separate experiments. Explicit fees were INR 86,177.50. Before-fee losses
were INR 27,643.38 with modeled slippage still included. Fees reduced 255
positive trades to zero or below. Neither foundation model beat the last
price on price MAE in any of its 20 stock and interval comparisons.

TimesFM at 60 minutes had 17 unfiltered base trades across nine sessions.
It earned INR 185.62 before explicit fees and lost INR 582.34 after fees.
Raw candle movement after entry was positive at 30 and 60 minutes on
average. Those observations include movement after exits. They cannot
establish fills or why a given position closed.

Phase 6B reproduces the original scenario and trade ledgers and adds
rejection reasons, exit reasons and separate delay and slippage scenarios.
See [the reproduction guide](PHASE6B.md). The original generated reports
and market data remain local. The study used paper execution and ended
before the sealed holdout. Phase 7F stayed paused.

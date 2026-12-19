# Continuous paper monitoring

This is an opt-in local simulation. Starting the worker requests market data. Initialization, replay and tests need no broker login. The portfolio experiments are exploratory. Only a separately initialized frozen trial can collect independent forward evidence.

## Prepare offline

Use the locked project environment from the README. Install the optional feed packages before running the complete test suite or using the feed.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-feed.txt
$env:HF_HUB_OFFLINE = "1"
& $py -m pytest -q
```

Create a reviewed list of ordinary NSE cash sessions, one YYYY-MM-DD per line, sorted and unique. Exclude weekends, exchange holidays, shortened days, special sessions and unexpected closures. Dates before 14 November 2026 are rejected. An optional generator subtracts a local holiday CSV with a Date or TradingDate column in DD-Mon-YYYY or YYYY-MM-DD format. Include coverage for each year. Check the export and resulting dates against [NSE's equity calendar](https://www.nseindia.com/resources/exchange-communication-holidays). The tool cannot verify that your export is complete.

Use the following template with locally verified dates, symbols and cash-market tokens. Keep outputs in the ignored directory. The generator requires a new file and initialization requires a new directory before the first opening.

```powershell
New-Item -ItemType Directory -Force paper-output | Out-Null
$desk = "paper-output/desk"
& $py -m app.paper_service calendar paper-output/sessions.txt --holidays paper-output/holidays.csv --from-date $firstDay --to-date $lastDay
# Review the dates before continuing. Repeat --instrument for up to five symbols.
& $py -m app.paper_service init $desk --calendar paper-output/sessions.txt --instrument "$symbol=$token"
& $py -m app.paper_service status $desk
```

Optional initialization flags

- `--trial-mode CASH` enables an independent, observation-only trial under `$desk/trial`. To test a predeclared strategy, supply its mode at initialization. The paper trial reads SYMBOL and SYMBOL_TOKEN from the process settings (defaults RELIANCE and 2885). Match the verified watchlist entry and freeze the intended starting capital, risk limits and model revisions before initialization. The trial uses its own settings and a single five-minute symbol. The program rejects the wrong token or a change of source. Leave the flag out for ordinary exploratory monitoring.

- `--history paper-output/history.txt` supplies an earlier reviewed list of completed dates strictly before today. Only five-minute feature history is fetched during warm-up. Warm-up never counts toward learning, P&L or trial evidence. Allow time before the first session. Incomplete warm-up stops being fetched near the opening. Never substitute historical prices for a missed forward quote.
- `--models` adds both locally pinned forecast models and their combinations. Verify local weights and inference latency first. The default uses technical signals only. This flag does not run a Phase 6 study.

## Start only after approval for market-data access

No worker is registered on installation. Use a trusted local environment for ANGEL_API_KEY, ANGEL_CLIENT_ID, ANGEL_PASSWORD, ANGEL_TOTP_SECRET, ANGEL_LOCAL_IP, ANGEL_PUBLIC_IP and ANGEL_MAC_ADDRESS. Supply these in the worker process environment. Never paste values into commands, Git, screenshots, logs or reports. Verify data entitlements, provider session requirements, token mappings, exchange timestamps, depth units, closed candles and actual response latency with a supervised feed check before relying on results. The feed uses fixed authentication, refresh and candle paths plus a quote subscription.

```powershell
# Foreground supervisor. Keep the host awake with a synchronized clock.
& $py -m app.paper_service watch $desk
# Controls from a second terminal with the same $py and $desk
& $py -m app.paper_service status $desk
& $py -m app.paper_service pause $desk
& $py -m app.paper_service resume $desk
& $py -m app.paper_service halt $desk
```

- `start` runs one worker. `watch` restarts failed workers with bounded backoff and stops after five consecutive short failures. A completed calendar exits. Restart the supervisor manually after a reboot. Each directory has an exclusive worker lease.
- `pause` suspends collection. A rejected login automatically pauses the feed. Fix the process environment and restart if needed. `resume` clears pause only. Any missed capture deadline remains a gap.
- `halt` latches a stop on new paper entries at the next synchronized batch. It never resumes a paused feed. Unfilled entries are cancelled and existing positions require executable observations to close. Check for unresolved exposure. Preserve all evidence and initialize a fresh directory after investigating a halt, changed source, settings or calendar. Do not remove halt flags or edit SQLite.
- Observe `health.json`, `dashboard.html`, `portfolios.json`, `notifications.json` and the SQLite ledger locally. The dashboard refreshes every 15 seconds. A heartbeat older than 45 seconds may indicate a stopped worker. Check the latest processed bar separately. Local alerts cannot reach you if the computer is offline.
- External messages are disabled by default. Optional SMTP over TLS on port 465 requires explicit `PAPER_ENABLE_EMAIL=yes` and PAPER_SMTP_HOST, PAPER_SMTP_USER, PAPER_SMTP_PASSWORD, PAPER_EMAIL_FROM and PAPER_EMAIL_TO. Only alert counts are sent. Failures remain queued for another attempt after five minutes. Leave email disabled unless approved.

## Reconciliation and timing

The optional trial receives newly observed bars directly through a separate reader. It records its own receipt time, decisions, costs and ledger in `trial/trial.sqlite` and `trial/paper.sqlite`. Its report is `trial/reports/latest.html`. Warm-up and shadow decisions never count. A stale or missing observation, a changed earlier observation or an unavailable required model interrupts the trial. Preserve the directory and review exposures. Start a fresh trial after correcting the cause. Rebuild evidence with `python -m app.paper_monitor paper-output/desk/trial --publish` under the same environment. An interruption or a suspended account blocks qualification.

For a 09:15–09:20 bar arriving at 09:20:03, the first modeled forward entry is 09:25. The stressed trial and stressed learner use 09:30 plus double the slippage. Scheduled entries already due at a completed bar's open are processed before an alert discovered at that bar's close. Equal scores prefer a narrower relative spread and then higher traded value. The final tie uses symbol order.

Forward costs include the NSE investor protection charge of 0.0000001% per side. Verify the complete rate schedule and account-specific rounding against the broker before interpreting performance. [Brokerage](https://www.angelone.in/support/charges-and-cashbacks/brokerage-charges) · [Transaction charges](https://www.angelone.in/exchange-transaction-charges)

## Interpret results

The simulation uses 72 five-minute bars beginning at 09:15 IST and ending at 15:15 IST. It requires complete candles and post-close quotes at most ten seconds old. The capture and decision window ends 30 seconds after close. Spread above 10 basis points, processing above five seconds or a missed observation suspends entries. A failed model signal halts affected accounts. Restart reconstructs balances from recorded decisions and checks input digests. Back up the directory with the worker stopped.

Technical signals require 50 aligned bars. Chronos-2 and TimesFM require 512 bars per interval, up to 86 ordinary sessions at 60 minutes. The four intervals are 5, 15, 30 and 60 minutes. Each strategy has four independent starting balances of ₹1,000, ₹10,000, ₹50,000 and ₹100,000. This gives 16 technical accounts or 80 including both individual models, their combination and the combination with technical signals. Never sum independent experiments into a single return.

Each account shares cash and limits across symbols. At most one position and two entries per day are allowed. Planned risk is capped at 0.25% per trade with daily, weekly and peak drawdown thresholds of 0.5%, 1% and 3%. Gaps and costs can exceed these thresholds. Entries wait an extra five-minute bar to avoid retroactive fills. Quotes gate eligibility. The paper engine simulates fills from OHLC prices and modeled costs. It does not reconstruct tick-level fills or exchange queue position. Reconcile cash, fees, slippage, open exposure and reasons for skips before interpreting results.

After a complete session, inspect `review.html` and `daily/YYYY-MM-DD.json`. Weekly totals refer to the simulated portfolios. Separate five-minute ₹100,000 learning experiments compare rolling fits against EMA and the first frozen 20-session fit. Later observations measure errors, drift, missed gains, losses and stressed costs. Review requires at least 60 subsequent evaluation sessions, adequate trades, favorable uncertainty bounds and drawdown checks. Gaps or suspended batches quarantine the evidence. RETAIN_FROZEN keeps the original policy. PAPER_REVIEW_ONLY permits human review only. There is no automatic promotion, scaling or modification of the active policy.

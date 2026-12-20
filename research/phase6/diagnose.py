"""Phase 6B. Offline, development-only replay of the frozen Phase 6 grid."""
import argparse
import csv
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from app.backtesting.engine import BacktestEngine, PaperTrader, create_risk_engine
from app.config import Settings
from app.economics import Fees, money
from research.phase6.next import GapFees, bars, forecasts

SYMBOLS = ('RELIANCE', 'HDFCBANK', 'ICICIBANK', 'INFY', 'TCS')
START, END = '2025-11-07', '2026-04-08'
KEY = ['symbol', 'timeframe', 'model', 'regime', 'condition']
STEP = pd.Timedelta(minutes=5)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def candles(root, symbol):
    return root / ('RELIANCE.csv' if symbol == 'RELIANCE' else symbol + '-p6.csv')


def calendar(root):
    days = (root / 'sessions.txt').read_text().splitlines()
    require(days == sorted(set(days)) and days[252] == START and days[-1] == END, 'calendar')
    common = set(days[252:])
    for symbol in SYMBOLS:
        dates = pd.read_csv(candles(root, symbol), usecols=['date']).date
        require(dates.str[:10].max() == END, 'unsealed input')
        counts = dates[dates.str[11:16].between('09:15', '15:29')].str[:10].value_counts()
        common.intersection_update(counts[counts == 375].index)
    require(len(common) == 101, 'session mismatch')
    return set(days[:252]) | common


def inputs(root, symbol, days):
    raw = pd.read_csv(candles(root, symbol), index_col='date', parse_dates=True)
    raw = raw.tz_localize('Asia/Kolkata').sort_index().between_time('09:15', '15:29')
    raw = raw[raw.index.strftime('%Y-%m-%d').isin(days)]
    raw = raw[raw.groupby(raw.index.normalize()).close.transform('size') == 375]
    require(raw.index.is_unique and np.isfinite(raw.to_numpy()).all(), 'bad candles')
    pred = forecasts(raw, START, END, [], symbol)
    hashes = json.loads((root / 'phase6-report.json').read_text())['cache_sha256']
    for tf in (5, 15, 30, 60):
        b = bars(raw, tf)
        digest = hashlib.sha256(b.close.to_numpy().tobytes() + b.index.asi8.tobytes()).hexdigest()[:16]
        ix = b.index[(b.index.strftime('%Y-%m-%d') >= START) &
                     (b.index.hour*60 + b.index.minute + tf + 60 <= 930)]
        for model in ('chronos', 'timesfm'):
            path = root / 'foundation-cache' / f'{symbol}-{tf}-{model}-{digest}.csv'
            require(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name], 'forecast hash')
            f = pd.read_csv(path)
            f.index = ix + pd.Timedelta(minutes=tf)
            f['price'] = b.loc[ix].close.to_numpy()
            f['expected'] = f.q50
            f['gate'] = f.q50 - f.price >= .3*(f.q90-f.q10)/2.56
            pred[tf, model] = f
    return bars(raw, 5).between_time('09:15', '15:10'), pred


def prepare(engine, base, pred):
    features = engine.indicators.calculate_all(base)
    rows = []
    for i, bar in enumerate(base.itertuples()):
        if str(bar.Index.date()) < START:
            continue
        when = bar.Index + STEP
        remaining = (900 - when.hour*60 - when.minute)//5
        signal = None
        if bar.volume and remaining >= 12:
            tech = engine.indicators.get_latest_indicators(features.iloc[:i+1])
            signal = engine.signal_engine.generate_signal(None, None, tech, mode='TECHNICAL')
        rows.append((bar, when, remaining, signal))
    require(len(rows) == 101*72, 'bar coverage')
    return rows, {k: {r.Index: (r.price, r.expected, r.gate) for r in frame.itertuples()}
                  for k, frame in pred.items()}


def hurdle(price, expected, signal, risk, fees):
    """Require an extra round of explicit fees as a buffer at decision time."""
    atr = signal.technical_indicators.get('atr', 0)
    volume = signal.technical_indicators.get('volume', 0)
    if not np.isfinite([atr, volume, expected, price]).all() or min(atr, volume, price) <= 0:
        return 'invalid inputs'
    entry = fees.fill(price, 'BUY')
    goal = min(money(entry + 3*atr), expected)
    if fees.fill(goal, 'SELL') <= entry:
        return 'below slippage'
    qty = fees.quantity(entry, money(entry-1.5*atr), goal, risk.capital*.9,
                        risk.budget(), min(100, int(volume*.01)))
    if not qty:
        return 'decision economics or risk'
    exit_price = fees.fill(goal, 'SELL')
    charges = fees.charge(entry, qty, 'BUY') + fees.charge(exit_price, qty, 'SELL')
    if money((exit_price-entry)*qty - 2*charges) <= 0:
        return 'insufficient margin'
    return None


def replay(settings, rows, lookup, key, delay, slip, policy, writer, *, veto=None):
    symbol, tf, model, filtered, condition = key
    tariff = Fees if model in ('cash', 'ema') else GapFees
    fees = tariff(slippage_percent=slip)
    if policy.startswith('forward'):
        fees = replace(tariff.forward(), slippage_percent=slip)
    book = PaperTrader(create_risk_engine(settings), fees)
    book.delay_bars = delay
    prefix = [policy, *key]
    for i, (bar, when, remaining, template) in enumerate(rows):
        book.on_bar(bar.Index, bar, terminal=i == len(rows)-1)
        if template is None or remaining < 12 + delay:
            reason = 'time or volume'
        elif book.position or book.pending:
            reason = 'busy'
        elif book.risk_engine.budget() <= 2*fees.minimum:
            reason = 'risk limit or fee floor'
        elif model == 'cash':
            reason = 'cash'
        elif model in ('ema', 'ema_gap'):
            book.queue(template)
            continue
        elif when not in lookup:
            reason = 'no closed forecast'
        else:
            price, expected, gate = lookup[when]
            if not np.isfinite(expected) or expected <= price:
                reason = 'nonpositive forecast'
            elif filtered and not gate:
                reason = 'filter'
            elif veto is not None and veto(when, price, expected):
                reason = 'research filter'
            elif policy in ('margin', 'forward_margin') and (cost_veto := hurdle(price, expected, template, book.risk_engine, fees)):
                reason = cost_veto
            else:
                book.queue(replace(template, signal='LONG', reason=model,
                                   chronos_forecast={'median_final': float(expected)}))
                continue
        book.log(when, 'SKIP', reason)
    require(not book.pending and not book.position, 'unresolved')
    for event in book.decisions:
        writer.writerow(prefix + [event['timestamp'], event['action'], event['reason']])
    trades = [dict(entry=t.entry_timestamp, exit=t.exit_timestamp, quantity=t.quantity,
                   net=t.pnl, fees=t.transaction_costs, reason=t.exit_reason,
                   slip=t.slippage, minutes=t.holding_minutes) for t in book.trades]
    require(sum(e['action'] == 'BUY' for e in book.decisions) == len(trades), 'buy count')
    return trades, max(x['drawdown_pct'] for x in book.equity_curve)


def worker(args):
    root, days, symbol, stage = args
    settings = Settings(_env_file=None, PAPER_TRADING=True, ENVIRONMENT='paper', SYMBOL=symbol,
                        INITIAL_CAPITAL=100000, MAX_RISK_PER_TRADE=250, DAILY_LOSS_LIMIT=500)
    require(settings.FORCE_EXIT_TIME == '15:00' and settings.MAX_HOLDING_CANDLES == 12, 'settings')
    rows, pred = prepare(BacktestEngine(settings), *inputs(root, symbol, days))
    grid = pd.read_csv(root / 'phase6-scenarios.csv')
    results, ledger = [], []
    with gzip.open(f'{stage}-{symbol}.csv.gz', 'wt', compresslevel=1, newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['policy', *KEY, 'timestamp', 'action', 'reason'])
        for row in grid[grid.symbol == symbol].itertuples():
            stress = row.condition == 'stress'
            key = (symbol, row.timeframe, row.model, row.regime, row.condition)
            delay, slip = int(stress), .10 if stress else .05
            if stage.startswith('forward'):
                delay += 1
            if stage == 'isolate':
                delay = int(not stress)
                key = (*key[:-1], 'slippage_only' if stress else 'delay_only')
            trades, dd = replay(settings, rows, pred.get(key[1:3]), key, delay, slip, stage, writer)
            meta = dict(zip(KEY, key), policy=stage, delay=delay, slip_pct=slip)
            net = money(sum(t['net'] for t in trades))
            fees = money(sum(t['fees'] for t in trades))
            if stage == 'audit':
                require((len(trades), net, fees) == (row.n, row.net, row.fees),
                        f'{key}: {net} vs {row.net}')
            results.append(dict(**meta, n=len(trades), net=net, fees=fees, dd=dd))
            ledger.extend(dict(**meta, **t) for t in trades)
    print(stage, symbol, len(ledger), flush=True)
    return results, ledger


def run(root, stage):
    if stage == 'isolate':
        require(Path('audit-results.csv').exists(), 'audit required')
    if stage == 'margin':
        require(Path('isolate-results.csv').exists(), 'isolated stress required')
    if stage.startswith('forward'):
        require(hasattr(Fees, 'forward') and Path('margin-results.csv').exists(),
                'current checkout and margin study required')
    else:
        require(not hasattr(Fees, 'forward'), 'use the frozen Phase 6 engine')
    days = calendar(root)
    with ProcessPoolExecutor(5) as pool:
        parts = list(pool.map(worker, [(root, days, s, stage) for s in SYMBOLS]))
    results, trades = [pd.DataFrame([r for part in parts for r in part[i]]) for i in (0, 1)]
    require(len(results) == 350 and not results.duplicated(KEY).any(), 'grid')
    if stage == 'audit':
        original = pd.concat([pd.read_csv(root/'foundation-trades.csv'),
                              pd.read_csv(root.parent/'next-trades.csv')])
        def sorted_rows(df):
            return df[original.columns].sort_values(KEY+['entry']).reset_index(drop=True)
        pd.testing.assert_frame_equal(sorted_rows(original), sorted_rows(trades), check_exact=True)
    results.to_csv(stage+'-results.csv', index=False)
    trades.to_csv(stage+'-trades.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', choices=['audit', 'isolate', 'margin', 'forward', 'forward_margin'])
    args = parser.parse_args()
    run(args.root, args.stage)

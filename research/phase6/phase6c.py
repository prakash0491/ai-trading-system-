"""Chronological paper experiments on the clipped Phase 6 development study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from research.phase6 import diagnose as d

VARIANTS = ('reference', 'calibration', 'regime', 'entry', 'exit', 'confirmation', 'selection')
MODELS = ('chronos', 'timesfm', 'ridge', 'drift')
SPLIT = '2026-02-06'


def regime(returns):
    trend = returns.rolling(12).sum()
    vol = returns.rolling(12).std()
    normal = vol.rolling(240).median().shift()
    return pd.Series(np.select([vol > 1.5*normal, trend > 2*vol, trend < -2*vol],
                               ['volatile', 'up', 'down'], default='sideways'), index=returns.index)


def confidence(frame, close):
    """Empirical up frequency by forecast strength using completed prior sessions."""
    goal = close.reindex(frame.index + pd.Timedelta(minutes=55)).to_numpy()
    strength = ((frame.expected/frame.price-1)*10000)
    bucket = pd.cut(strength, [0, 15, 30, 60, np.inf], labels=False)
    dates = frame.index.strftime('%Y-%m-%d')
    daily = pd.DataFrame(dict(day=dates, bucket=bucket, hit=np.where(
        np.isfinite(goal), (goal > frame.price).astype(float), np.nan)))
    stats = daily.groupby(['day','bucket']).hit.agg(['sum','count']).unstack(fill_value=0)
    history = stats.cumsum().shift(fill_value=0)
    probability = (history['sum']+5)/(history['count']+10)
    return {when: (float(probability.at[day, b]), int(history['count'].at[day, b]))
            for when, day, b in zip(frame.index, dates, bucket)
            if pd.notna(b) and day in history.index}


def ranking(ledger, days):
    out = {}
    ledger = ledger.assign(day=ledger.entry.str[:10])
    for (tf, condition), group in ledger.groupby(['timeframe','condition']):
        stats = group.groupby(['day','model']).net.agg(['sum','count']).unstack(fill_value=0)
        hist = stats.reindex(days, fill_value=0).rolling(30, min_periods=1).sum().shift()
        for day, row in hist.iterrows():
            scores = row['sum'] / (row['count']+10)
            scores = scores[row['count'] >= 5]
            if len(scores):
                out[tf, condition, day] = scores.idxmax() if scores.max() > 0 else 'cash'
    return out


class Discard:
    def writerow(self, row):
        pass


def worker(args):
    root, days, symbol, benchmark = args
    settings = d.Settings(_env_file=None, PAPER_TRADING=True, ENVIRONMENT='paper', SYMBOL=symbol,
                          INITIAL_CAPITAL=100000, MAX_RISK_PER_TRADE=250, DAILY_LOSS_LIMIT=500)
    base, pred = d.inputs(root, symbol, days)
    rows, lookup = d.prepare(d.BacktestEngine(settings), base, pred)
    conf = {k: confidence(f, base.close) for k,f in pred.items()}
    past = base.close.groupby(base.index.normalize()).pct_change()
    categories = regime(past)
    move = base.close.groupby(base.index.normalize()).pct_change(3)
    local = benchmark[(benchmark.symbol == symbol) & ~benchmark.regime & benchmark.model.isin(MODELS)]
    selected = ranking(local, sorted(day for day in days if day >= d.START))
    original = pd.read_csv(root/'phase6-scenarios.csv').query('symbol==@symbol and not regime')
    horizon = pd.Timedelta(minutes=60)
    report, entries, regimes = [], [], []
    for variant in VARIANTS:
        for row in original.itertuples():
            key = tuple(getattr(row, name) for name in d.KEY)
            _,tf,model,_,condition = key
            if variant != 'reference' and model not in MODELS:
                continue
            if variant == 'confirmation' and tf == 60:
                other = 30
            else:
                other = next((v for v in (15,30,60) if v > tf), 60)
            alternate = pred.get((other, model))
            def veto(when, price, expected):
                cutoff = when-d.STEP
                day = str(when.date())
                if variant == 'calibration':
                    prob,n = conf[tf,model].get(when,(.5,0))
                    return n < 30 or prob <= .5
                if variant == 'regime':
                    return categories.at[cutoff] in ('down','volatile')
                if variant == 'entry':
                    change = move.at[cutoff]
                    return not np.isfinite(change) or change < 0
                if variant == 'confirmation':
                    index = alternate.index.searchsorted(when, side='right')-1
                    if index < 0:
                        return True
                    stamp = alternate.index[index]
                    point = alternate.iloc[index]
                    return when-stamp >= horizon or stamp.date()!=when.date() or point.expected <= point.price
                if variant == 'selection':
                    return selected.get((tf,condition,day),'cash') != model
                return False

            cfg = settings.model_copy(update={'MAX_HOLDING_CANDLES':6}) if variant=='exit' else settings
            stress = condition == 'stress'
            trades, dd = d.replay(cfg, rows, lookup.get((tf,model)), key, 1+int(stress),
                                  .10 if stress else .05, 'forward_margin', Discard(),
                                  veto=veto if variant != 'reference' else None)
            if variant == 'reference':
                cols = ['entry','exit','quantity','net','fees','reason','slip','minutes']
                match = benchmark
                for name,value in zip(d.KEY,key):
                    match = match[match[name]==value]
                expected = list(match[cols].itertuples(index=False,name=None))
                actual = [tuple(t[c] for c in cols) for t in trades]
                d.require(expected == actual, f'reference mismatch {key}')
            for trade in trades:
                d.require(d.START <= trade['entry'][:10] == trade['exit'][:10] <= d.END,
                          'trade outside study')
                entries.append(dict(zip(d.KEY,key),variant=variant,**trade))
                if variant == 'reference':
                    decision = pd.Timestamp(trade['entry'])-(1+int(stress))*d.STEP
                    regimes.append(dict(zip(d.KEY,key),regime_at_entry=categories.at[decision-d.STEP],
                                        net=trade['net']))
            for window in ('early','late'):
                scope = [t for t in trades if (t['entry'][:10]<=SPLIT)==(window=='early')]
                report.append(dict(zip(d.KEY,key),variant=variant,window=window,n=len(scope),
                                   net=d.money(sum(t['net'] for t in scope)),
                                   fees=d.money(sum(t['fees'] for t in scope)),full_drawdown_pct=dd))
        print(symbol, variant, flush=True)
    return report,entries,regimes


def main(root, reference):
    days = d.calendar(root)
    benchmark = pd.read_csv(reference)
    d.require(benchmark.entry.str[:10].between(d.START,d.END).all(),'invalid reference dates')
    with ProcessPoolExecutor(5) as pool:
        parts = list(pool.map(worker, [(root,days,s,benchmark[benchmark.symbol==s])
                                      for s in d.SYMBOLS]))
    results,trades,regimes = [pd.DataFrame([row for part in parts for row in part[i]]) for i in range(3)]
    keys = [*d.KEY,'variant','window']
    trades['window'] = np.where(trades.entry.str[:10]<=SPLIT,'early','late')
    sums = trades.groupby(keys).net.agg(['size','sum']).reset_index()
    check = results.merge(sums,on=keys,how='outer',validate='1:1').fillna(0)
    d.require((check.n==check['size']).all() and (check.net-check['sum']).abs().max()<.001,
              'ledger totals')
    results.to_csv('scenarios.csv',index=False)
    trades.to_csv('trades.csv',index=False)
    regimes.groupby(['model','timeframe','condition','regime_at_entry']).net.agg(
        ['size','sum','mean']).round(3).to_csv('regimes.csv')
    results[results.model.isin(MODELS)].groupby(['variant','window','condition']).agg(
        n=('n','sum'),net=('net','sum'),fees=('fees','sum'),
        worst_drawdown_pct=('full_drawdown_pct','max')).round(3).to_csv('comparison.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('reference',type=Path)
    args = parser.parse_args()
    main(args.root,args.reference)

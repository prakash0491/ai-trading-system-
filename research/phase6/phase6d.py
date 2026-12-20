"""Offline Phase 6D comparison with the original Phase 6C execution harness."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from app.paper_learning import analyze
from app.backtesting.research import interval
from research.phase6 import diagnose as d
from research.phase6.phase6c import Discard, SPLIT


def candidates(pred):
    for tf in (5, 15, 30, 60):
        ridge, drift, chronos, timesfm = (pred[tf, model] for model in
                                        ('ridge','drift','chronos','timesfm'))
        price = ridge.price
        # Drift derives from a signed trailing return. Reverse it for a fixed
        # mean-reversion comparator. No fitted weights or tuned thresholds.
        yield tf, 'contrarian', price, 2*price-drift.expected
        yield tf, 'momentum', price, drift.expected
        yield tf, 'ridge', price, ridge.expected
        pair = pd.concat([chronos.expected, timesfm.expected], axis=1).dropna()
        yield tf, 'foundation_mean', chronos.price, pair.mean(axis=1)
        mixed = pd.concat([ridge.expected, timesfm.expected], axis=1).dropna()
        yield tf, 'ridge_timesfm_mean', price, mixed.mean(axis=1)
        agree = mixed.gt(price, axis=0).all(axis=1)
        yield tf, 'ridge_timesfm_agree', price, mixed.min(axis=1).where(agree)


def worker(args):
    root, dates, symbol = args
    settings = d.Settings(_env_file=None, PAPER_TRADING=True, ENVIRONMENT='paper', SYMBOL=symbol,
                          INITIAL_CAPITAL=100000, MAX_RISK_PER_TRADE=250, DAILY_LOSS_LIMIT=500)
    base,pred = d.inputs(root,symbol,dates)
    rows,_ = d.prepare(d.BacktestEngine(settings),base,{})
    dev = base.index.strftime('%Y-%m-%d') >= d.START
    warm = sorted(set(base.index[~dev].strftime('%Y-%m-%d')))[-20:]
    evaluation = sorted(set(base.index[dev].strftime('%Y-%m-%d')))
    output = []
    daily_output = []
    def add(model,tf,condition,trades,dd, arm):
        for t in trades:
            day = t['entry'][:10]
            d.require(day in evaluation and day == t['exit'][:10], 'trade outside development')
            output.append(dict(symbol=symbol,model=model,timeframe=tf,condition=condition,
                               arm=arm,full_drawdown_pct=dd,**t))
        by_day = {}
        for t in trades:
            by_day.setdefault(t['entry'][:10], []).append(t)
        for day in evaluation:
            subset = by_day.get(day,[])
            daily_output.append(dict(symbol=symbol,model=model,timeframe=tf,condition=condition,
                                     arm=arm,date=day,n=len(subset),
                                     net=d.money(sum(t['net'] for t in subset)),
                                     fees=d.money(sum(t['fees'] for t in subset)),
                                     full_drawdown_pct=dd))
    for tf, model, price, expected in candidates(pred):
        opportunities = {ts:(price.at[ts], v, True)
                         for ts,v in expected.dropna().items()}
        for condition, delay, slip in [('base',1,.05),('stress',2,.10)]:
            key = (symbol,tf,model,False,condition)
            trades,dd = d.replay(settings,rows,opportunities,key,delay,slip,
                                'forward_margin',Discard())
            add(model,tf,condition,trades,dd,'forecast')
    print(symbol,'forecast models complete',flush=True)
    data = base[dev | base.index.strftime('%Y-%m-%d').isin(warm)]
    d.require(len(warm)==20 and len(data)==121*72,'learner sample')
    for arm,freeze in [('rolling',None),('frozen',warm[-1])]:
        result = analyze(data,settings,freeze_after=freeze)
        d.require([x['date'] for x in result['daily']]==evaluation,'learner coverage')
        d.require(all(x['trained_through']<x['date'] for x in result['daily']),'learner leakage')
        pd.DataFrame(result['daily']).to_csv(f'learner-{symbol}-{arm}-daily.csv',index=False)
        for name,stats in result['books'].items():
            trades = [dict(entry=t['entry_timestamp'],exit=t['exit_timestamp'],quantity=t['quantity'],
                           net=t['pnl'],fees=t['transaction_costs'],reason=t['exit_reason'],
                           slip=t['slippage'],minutes=t['holding_minutes']) for t in stats['ledger']]
            add('adaptive' if name.startswith('learned') else 'learner_ema',5,
                'stress' if name.endswith('stress') else 'base',trades,stats['max_dd_pct'],arm)
        print(symbol,arm,'learner complete',flush=True)
    return output,daily_output


def main(root, comparison):
    dates = d.calendar(root)
    with ProcessPoolExecutor(5) as pool:
        parts = list(pool.map(worker,[(root,dates,s) for s in d.SYMBOLS]))
    trades,daily = (pd.DataFrame([row for part in parts for row in part[i]]) for i in (0,1))
    d.require(len(daily)==5*56*101,'incomplete grid')
    keys = ['symbol','model','timeframe','condition','arm']
    totals = trades.groupby(keys).net.agg(['size','sum']).reset_index()
    checks = daily.groupby(keys)[['n','net']].sum().reset_index().merge(
        totals,on=keys,how='outer',validate='1:1').fillna(0)
    d.require((checks.n==checks['size']).all() and (checks.net-checks['sum']).abs().max()<.001,
              'ledger mismatch')
    previous = pd.read_csv(comparison/'scenarios.csv')
    previous = previous[(previous.variant.isin(['reference','confirmation','calibration'])) &
                        previous.model.isin(['chronos','timesfm','ridge','drift'])]
    previous = previous.rename(columns={'variant':'arm'})
    daily['window'] = np.where(daily.date<=SPLIT,'early','late')
    group = keys+['window']
    results = daily.groupby(group).agg(n=('n','sum'),net=('net','sum'),fees=('fees','sum'),
                                       full_drawdown_pct=('full_drawdown_pct','max')).reset_index()
    best = daily.groupby(group).net.max().clip(lower=0).reset_index(name='best_day')
    results = results.merge(best,on=group,validate='1:1')
    results['without_best'] = results.net-results.best_day
    results.round(4).to_csv('scenarios.csv',index=False)
    trades.to_csv('trades.csv',index=False)
    daily.to_csv('daily.csv',index=False)
    reference = pd.read_csv(comparison/'trades.csv').query(
        "variant=='reference' and model in ['chronos','timesfm','ridge','drift']")
    ridge = reference[reference.model=='ridge']
    reproduced = trades[(trades.model=='ridge') & (trades.arm=='forecast')]
    d.require(len(ridge)==len(reproduced)==0,'ridge baseline differs')
    combined = pd.concat([results,previous])
    combined.groupby(['arm','model','timeframe','window','condition']).agg(
        n=('n','sum'),net=('net','sum'),fees=('fees','sum'),
        worst_drawdown_pct=('full_drawdown_pct','max')).round(4).to_csv('comparison.csv')
    daily.groupby(['arm','model','timeframe','condition','date']).net.sum().groupby(
        level=[0,1,2,3]).apply(lambda x:str(interval(x.tolist()))).to_csv('intervals.csv')

    learner = daily[daily.model=='adaptive'].groupby(['condition','date','arm']).net.sum().unstack()
    differences = learner['rolling']-learner['frozen']
    differences.groupby(level='condition').apply(
        lambda x:str(interval(x.tolist()))).to_csv('learner-paired-intervals.csv')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('comparison',type=Path)
    args = parser.parse_args()
    main(args.root,args.comparison)

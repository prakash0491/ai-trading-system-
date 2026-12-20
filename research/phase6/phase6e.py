"""Offline robustness checks of frozen Phase 6C and 6D paper strategies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from app import paper_learning as learning
from app.backtesting.research import interval
from app.forward_rules import ENTRY_DELAY, STRESS_DELAY
from research.phase6 import diagnose as d
from research.phase6.phase6c import Discard, SPLIT
from research.phase6.phase6d import candidates

STRESSES = {
    'base': (ENTRY_DELAY, .05),
    'delay_only': (STRESS_DELAY, .05),
    'slippage_only': (ENTRY_DELAY, .10),
    'stress': (STRESS_DELAY, .10),
    'wide_slippage': (STRESS_DELAY, .20),
}
FRAMES = (5, 15, 30, 60)
KEY = ['symbol','model','timeframe','condition']


def confirmation(frame, when):
    i = frame.index.searchsorted(when, side='right')-1
    if i < 0:
        return False
    stamp = frame.index[i]
    return (stamp.date()==when.date() and when-stamp<pd.Timedelta(minutes=60)
            and frame.expected.iat[i]>frame.price.iat[i])


def learner(base, settings, days):
    inputs, bars = learning.features(base)
    books = {name:learning.new_book(settings) for name in STRESSES}
    for name, (delay, slip) in STRESSES.items():
        books[name].delay_bars = delay
        books[name].fees = replace(books[name].fees,slippage_percent=slip)
    history, model = [], {}
    for date, day in bars.groupby(bars.index.normalize()):
        stamp = str(date.date())
        if stamp >= d.START:
            d.require(model['through']<stamp and stamp in days,'learner checkpoint')
        examples = learning.session_examples(
            settings,list(day.itertuples()),inputs.loc[day.index].to_numpy(),
            model,{'learned_'+k:b for k,b in books.items()} if stamp>=d.START else {})
        d.require(bool(examples) and all(not b.pending and not b.position for b in books.values()),
                  'unresolved or unusable learner session')
        history.append(examples)
        if len(history)>=learning.MIN_HISTORY:
            model = learning.train(history)
    return books


def worker(args):
    root, calendar, symbol = args
    settings = d.Settings(_env_file=None, PAPER_TRADING=True, ENVIRONMENT='paper',SYMBOL=symbol,
                          INITIAL_CAPITAL=100000,MAX_RISK_PER_TRADE=250,DAILY_LOSS_LIMIT=500)
    base,pred = d.inputs(root,symbol,calendar)
    days = sorted(day for day in calendar if day>=d.START)
    rows, lookup = d.prepare(d.BacktestEngine(settings),base,pred)
    forecasts = {tf:(price,target) for tf,model,price,target in candidates(pred)
                 if model=='ridge_timesfm_mean'}
    summaries, ledger = [], []
    def record(model,tf,condition,trades,dd):
        delay,slip = STRESSES[condition]
        key = dict(symbol=symbol,model=model,timeframe=tf,condition=condition)
        for trade in trades:
            d.require(trade['entry'][:10] in days and trade['entry'][:10]==trade['exit'][:10],
                      'out of scope')
            ledger.append(dict(**key,**trade))
        summaries.append(dict(**key,delay=delay,slippage_bp=100*slip,
                              max_drawdown_pct=dd))
    for tf in FRAMES:
        other = {5:15,15:30,30:60,60:30}[tf]
        alternate = pred[other,'timesfm']
        price,target = forecasts[tf]
        ensemble = {stamp:(price.at[stamp], v, True) for stamp,v in target.items()}
        for condition,(delay,slip) in STRESSES.items():
            for model, signals, veto in [
                ('timesfm_confirmation',lookup[tf,'timesfm'],
                 lambda when,p,e:not confirmation(alternate,when)),
                ('ridge_timesfm_mean',ensemble,None),
            ]:
                key = (symbol,tf,model,False,condition)
                trades,dd = d.replay(settings,rows,signals,key,delay,slip,
                                    'forward_margin',Discard(),veto=veto)
                record(model,tf,condition,trades,dd)
    print(symbol,'forecast grid complete',flush=True)
    warm = sorted(set(base.index[base.index.strftime('%Y-%m-%d')<d.START].strftime('%Y-%m-%d')))[-20:]
    sample = base[base.index.strftime('%Y-%m-%d').isin(warm+days)]
    d.require(len(sample)==121*72,'learner sample')
    for condition,book in learner(sample,settings,days).items():
        trades = [dict(entry=t.entry_timestamp,exit=t.exit_timestamp,quantity=t.quantity,
                       net=t.pnl,fees=t.transaction_costs,reason=t.exit_reason,slip=t.slippage)
                  for t in book.trades]
        record('adaptive',5,condition,trades,max(e['drawdown_pct'] for e in book.equity_curve))
    print(symbol,'learner complete',flush=True)
    return summaries,ledger


def reconcile(trades, prior_c, prior_d):
    c = pd.read_csv(prior_c/'trades.csv').query("variant=='confirmation' and model=='timesfm'")
    c = c.assign(model='timesfm_confirmation')
    prev_d = pd.read_csv(prior_d/'trades.csv')
    f = prev_d.query("model=='ridge_timesfm_mean' or (model=='adaptive' and arm=='rolling')")
    old = pd.concat([c,f])
    cols = KEY+['entry','exit','quantity','net','fees','reason','slip']
    new = trades[trades.condition.isin(['base','stress'])]
    def ordered(df):
        return df[cols].sort_values(KEY+['entry']).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered(new),ordered(old),check_exact=True)


def report(summary,trades,days):
    trade = trades.assign(day=trades.entry.str[:10])
    d.require(not trade.duplicated(KEY+['entry']).any(),'duplicate trade')
    realized = trade.groupby(KEY+['day']).agg(n=('net','size'),net=('net','sum'),
                                              fees=('fees','sum'),slip=('slip','sum')).reset_index()
    d.require(realized.n.max()<=2,'daily cap')
    daily = summary.merge(pd.DataFrame({'day':days}),how='cross').merge(
        realized,on=KEY+['day'],how='left',validate='1:1').fillna(0)
    d.require(daily.n.sum()==len(trades) and abs(daily.net.sum()-trades.net.sum())<.001,
              'ledger reconciliation')
    daily['window'] = np.where(daily.day<=SPLIT,'early','late')
    def metrics(frame):
        pnl = frame.net
        ci = interval(pnl.tolist())
        return pd.Series(dict(n=frame.n.sum(),net=pnl.sum(),fees=frame.fees.sum(),
                              positive_days=pnl.gt(0).sum(),active_days=frame.n.gt(0).sum(),
                              without_best=pnl.sum()-max(0,pnl.max()),ci_low=ci[0],ci_high=ci[1]))
    windows = pd.concat([daily,daily.assign(window='full')])
    per_stock = windows.sort_values('day').groupby(KEY+['window']).apply(
        metrics,include_groups=False).reset_index()
    aggregate_daily = windows.groupby(['model','timeframe','condition','window','day']).agg(
        n=('n','sum'),net=('net','sum'),fees=('fees','sum')).reset_index()
    combined = aggregate_daily.groupby(['model','timeframe','condition','window']).apply(
        metrics,include_groups=False).reset_index()
    daily.to_csv('daily.csv',index=False)
    per_stock.merge(summary,on=KEY,validate='m:1').round(4).to_csv('robustness.csv',index=False)
    combined.round(4).to_csv('comparison.csv',index=False)


def main(root, prior_c, prior_d):
    calendar = d.calendar(root)
    with ProcessPoolExecutor(5) as pool:
        parts = list(pool.map(worker,[(root,calendar,s) for s in d.SYMBOLS]))
    summary,trades = [pd.DataFrame([r for part in parts for r in part[i]]) for i in (0,1)]
    d.require(len(summary)==225 and not summary.duplicated(KEY).any(),'scenario grid')
    reconcile(trades,prior_c,prior_d)
    report(summary,trades,sorted(day for day in calendar if day>=d.START))
    trades.to_csv('trades.csv',index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for name in ('root','phase6c','phase6d'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    main(args.root,args.phase6c,args.phase6d)

"""Strictly offline research on closed NSE candles."""
from pathlib import Path
import argparse
from dataclasses import dataclass,replace
import numpy as np
import pandas as pd
from app.config import Settings
from app.backtesting.engine import BacktestEngine
from app.economics import Fees
from app.backtesting.research import daily,interval

@dataclass(frozen=True)
class GapFees(Fees):
    def quantity(self, entry, stop, target, cash, budget, limit, gap_percent=.1):
        return super().quantity(entry,stop,target,cash,budget,limit,max(.5,gap_percent))

def bars(raw,minutes):
    groups=raw.groupby([raw.index.normalize(),(raw.index.hour*60+raw.index.minute-555)//minutes])
    b=groups.agg(dict(open='first',high='max',low='min',close='last',volume='sum'))
    b=b[groups.size()==minutes]
    b.index=pd.DatetimeIndex([d+pd.Timedelta(minutes=555+i*minutes) for d,i in b.index])
    return b

def features(b,n):
    p=b.close
    r=p.pct_change()
    vol=r.rolling(20).std()
    direction=p.pct_change(6)
    x=pd.DataFrame(dict(last=r,trend=direction,vol=vol,range=(b.high-b.low)/p,ema=p.ewm(span=8).mean()/p.ewm(span=20).mean()-1))
    target=p.groupby(p.index.normalize()).shift(-n)/p-1
    return x,target

def forecasts(raw,start,stop,quality,symbol):
    out={}
    for tf in (5,15,30,60):
        b=bars(raw,tf)
        x,y=features(b,60//tf)
        fit=(x.index.strftime('%Y-%m-%d')<start)&y.notna()&x.notna().all(axis=1)
        train=x[fit]
        assert len(train)>100 and train.index.max().date()<pd.Timestamp(start).date()
        scale=train.std().clip(lower=1e-8)
        center=train.mean()
        a=(train-center)/scale
        coef=np.linalg.solve(a.T@a+20*np.eye(a.shape[1]),a.T@(y[fit]-y[fit].mean()))
        ridge=(x-center).div(scale)@coef+y[fit].mean()
        drift=x.trend*min(1,60/tf/6)
        regime=(x.ema>0)&(x.vol<=train.vol.quantile(.8))
        for model,f in [('drift',drift),('ridge',ridge)]:
            pred=pd.DataFrame(dict(price=b.close,expected=b.close*(1+f),gate=regime))
            good=(x.index.strftime('%Y-%m-%d')>=start)&(x.index.strftime('%Y-%m-%d')<=stop)&y.notna()&f.notna()
            err=abs((f-y)*b.close)[good]
            naive=abs(y*b.close)[good]
            quality.append(dict(symbol=symbol,timeframe=tf,model=model,n=len(err),mae=err.mean(),last=naive.mean(),hit=(np.sign(f[good])==np.sign(y[good])).mean()))
            pred.index+=pd.Timedelta(minutes=tf)
            out[(tf,model)]=pred
    return out

def run(only=None,output_prefix='next',controls=True):
    calendar=Path('sessions.txt').read_text().splitlines()
    dates=[d for d in calendar[252:377] if d<='2026-04-08']
    start,stop=dates[0],dates[-1]
    symbols=('RELIANCE','HDFCBANK','ICICIBANK','INFY','TCS')
    scope=set(dates)
    for symbol in symbols:
        filename='RELIANCE.csv' if symbol=='RELIANCE' else symbol+'-p6.csv'
        timestamps=pd.read_csv(filename,usecols=['date']).date
        regular=timestamps[timestamps.str[:10].isin(dates)&timestamps.str[11:16].between('09:15','15:29')]
        counts=regular.str[:10].value_counts()
        scope.intersection_update(counts[counts==375].index)
    dates=sorted(scope)
    print('Common complete dates',len(dates),flush=True)
    result=[]; quality=[]; ledger=[]; references=[]
    for symbol in ((only,) if only else symbols):
        file=Path('RELIANCE.csv' if symbol=='RELIANCE' else symbol+'-p6.csv')
        raw=pd.read_csv(file,index_col='date',parse_dates=True).tz_localize('Asia/Kolkata').sort_index()
        raw=raw.loc['2025-02-01':stop,['open','high','low','close','volume']].between_time('09:15','15:29')
        assert raw.index.is_unique and np.isfinite(raw.to_numpy()).all()
        assert (raw.low<=raw[['open','close']].min(axis=1)).all() and (raw.high>=raw[['open','close']].max(axis=1)).all()
        for ref in Path('.').glob('multi-*.csv'):
            for line in ref.read_text().splitlines():
                v=[s.strip() for s in line.split(',')]
                if v[0]!=symbol:continue
                d=pd.Timestamp(v[2]).strftime('%Y-%m-%d')
                if d not in set(raw.index.strftime('%Y-%m-%d')):continue
                g=raw.loc[d]
                mt=[g.open.iloc[0],g.high.max(),g.low.min(),g.close.iloc[-1]]
                references.append(dict(symbol=symbol,date=d,**{k:round(a-float(b),4) for k,a,b in zip(('open','high','low','last'),mt,v[4:8])}))
        raw=raw[raw.index.strftime('%Y-%m-%d').isin(calendar)]
        size=raw.groupby(raw.index.normalize()).size()
        raw=raw[raw.index.normalize().isin(size[size==375].index)]
        raw=raw[(raw.index.strftime('%Y-%m-%d')<start)|raw.index.strftime('%Y-%m-%d').isin(scope)]
        base=bars(raw,5).between_time('09:15','15:10')
        assert scope<=set(base.index.strftime('%Y-%m-%d'))
        predictions=forecasts(raw,start,stop,quality,symbol)
        engine=BacktestEngine(Settings(_env_file=None,PAPER_TRADING=True,ENVIRONMENT='paper',SYMBOL=symbol,INITIAL_CAPITAL=100000,MAX_RISK_PER_TRADE=250,DAILY_LOSS_LIMIT=500))
        indicator_cache={}
        original=engine.signal_engine.generate_signal
        for tf,model in ([(5,'cash'),(5,'ema'),(5,'ema_gap')] if controls else [])+list(predictions):
            for condition in ('base','stress'):
                stressed=condition=='stress'
                engine.fees=(GapFees if model not in ('cash','ema') else Fees)(slippage_percent=.10 if stressed else .05)
                for gate in ([False,True] if (tf,model) in predictions else [False]):
                    current=[-1]
                    # Event loop passes calculated indicators, whose row timestamp is retained here.
                    get=engine.indicators.get_latest_indicators
                    def indicator(frame):
                        current[0]=frame.index[-1]+pd.Timedelta(minutes=5)
                        if current[0] not in indicator_cache:
                            indicator_cache[current[0]]=get(frame)
                        return indicator_cache[current[0]]
                    def signal(a,b,tech,mode):
                        entry=original(None,None,tech,mode='TECHNICAL')
                        if model=='cash':
                            return replace(entry,signal='NO_TRADE',reason='cash')
                        if model in ('ema','ema_gap'):return entry
                        f=predictions[(tf,model)]
                        when=current[0]
                        if when not in f.index:return replace(entry,signal='NO_TRADE',reason='no closed signal bar')
                        p=f.loc[when]
                        if not np.isfinite(p.expected) or p.expected<=p.price or (gate and not p.gate):
                            return replace(entry,signal='NO_TRADE',reason='forecast or regime veto')
                        return replace(entry,signal='LONG',reason=model,chronos_forecast={'median_final':float(p.expected)})
                    engine.indicators.get_latest_indicators=indicator
                    engine.signal_engine.generate_signal=signal
                    try:
                        # Stop at April 8 and never use the reserved dates.
                        r=engine.run_modes(base,{'research':'TECHNICAL'},evaluate_from=pd.Timestamp(start).date(),sessions=set(calendar),delay_bars=int(stressed))['research']
                    finally:engine.indicators.get_latest_indicators=get
                    ds=daily(r)
                    assert list(ds)==dates and not r.pending and not r.exposure and not r.unresolved
                    assert abs(sum(ds.values())-r.metrics.net_pnl)<.011
                    item=dict(symbol=symbol,timeframe=tf,model=model,regime=gate,condition=condition)
                    for t in r.trades:
                        assert t.side=='LONG' and t.entry_timestamp[:10]==t.exit_timestamp[:10] in scope
                        assert abs((t.exit_price-t.entry_price)*t.quantity-t.transaction_costs-t.pnl)<.0051
                        ledger.append(dict(**item,entry=t.entry_timestamp,exit=t.exit_timestamp,quantity=t.quantity,net=t.pnl,fees=t.transaction_costs))
                    result.append(dict(**item,n=len(r.trades),net=r.metrics.net_pnl,fees=r.metrics.total_costs,dd=r.metrics.max_drawdown_pct,locked=r.risk['locked'],w1=round(sum(v for d,v in ds.items() if d<='2026-02-06'),2),w2=round(sum(v for d,v in ds.items() if d>'2026-02-06'),2),ci=interval(list(ds.values()))))
        print(symbol,'complete',flush=True)
        for name,data in [('strategies',result),('quality',quality),('trades',ledger),('reference',references)]:
            pd.DataFrame(data).to_csv(output_prefix+'-'+name+('-'+only if only else '')+'.csv',index=False)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--only',choices=('RELIANCE','HDFCBANK','ICICIBANK','INFY','TCS'))
    run(cli.parse_args().only)

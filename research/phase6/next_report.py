"""Summarize the pre-reserve research and verify ledgers."""
from pathlib import Path
import pandas as pd
from next import GapFees
from app.economics import Fees

def verify():
    f=Fees()
    g=GapFees()
    tested=0
    tighter=0
    for p in (250,1000,1500,3200,4200):
        for b in (20,100,250):
            for stop in (.003,.01,.018):
                stop=p*(1-stop)
                target=p*1.025
                q=g.quantity(p,stop,target,90000,b,100)
                assert q<=f.quantity(p,stop,target,90000,b,100)
                tighter+=q<f.quantity(p,stop,target,90000,b,100)
                if q:
                    exit=g.fill(stop*.995,'SELL')
                    assert (p-exit)*q+g.charge(p,q,'BUY')+g.charge(exit,q,'SELL')<=b+.0051
                tested+=1
    assert tighter
    s=pd.read_csv('next-strategies.csv')
    t=pd.read_csv('next-trades.csv')
    q=pd.read_csv('next-quality.csv')
    refs=pd.read_csv('next-reference.csv')
    k=['symbol','timeframe','model','regime','condition']
    a=t.groupby(k).agg(net=('net','sum'),n=('net','size'),fees=('fees','sum')).reset_index()
    v=s.merge(a,on=k,how='left',suffixes=('','_ledger')).fillna(0)
    for col in ['net','n','fees']:assert ((v[col]-v[col+'_ledger']).abs()<.011).all()
    assert len(s)==190 and len(q)==40 and len(s.symbol.unique())==5
    assert t.entry.str[:10].max()<='2026-04-08'
    assert (s.net-s.w1-s.w2).abs().max()<.011
    q['delta']=q.mae-q['last']
    q['weighted']=q.delta*q.n
    forecasts=q.groupby(['timeframe','model']).agg(n=('n','sum'),weighted=('weighted','sum'),improved=('delta',lambda x:int((x<0).sum())))
    forecasts['MAE difference']=forecasts.weighted/forecasts.n
    forecasts=forecasts.drop(columns='weighted').round(3)
    main=s.groupby(['timeframe','model','regime','condition']).agg(net=('net','sum'),trades=('n','sum'),profitable=('net',lambda x:int((x>0).sum())),drawdown=('dd','max')).round(2)
    main.to_csv('next-comparison.csv')
    forecasts.to_csv('next-model-summary.csv')
    paired=s.pivot(index=['symbol','timeframe','model','regime'],columns='condition',values=['net','w1','w2','dd','n','locked'])
    good=paired[(paired[('net','base')]>0)&(paired[('net','stress')]>0)&(paired[('w1','base')]>0)&(paired[('w2','base')]>0)]
    print('Sizing',tested,'cases with',tighter,'reductions')
    print('Reference maximum absolute price differences',refs[['open','high','low','last']].abs().max().to_dict())
    print('Positive in both base subperiods and stressed aggregate',good.index.tolist())
    print(main.to_string())
    print(forecasts.to_string())
if __name__=='__main__':verify()

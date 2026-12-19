"""Compare the two foundation models with the verified simpler-model study."""
from pathlib import Path
import argparse
import pandas as pd

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('reference',type=Path)
    args=cli.parse_args()
    f=pd.read_csv('foundation-strategies.csv')
    q=pd.read_csv('foundation-quality.csv')
    t=pd.read_csv('foundation-trades.csv')
    baseline=pd.read_csv(args.reference/'next-strategies.csv')
    quality=pd.read_csv(args.reference/'next-quality.csv')
    dims=['symbol','timeframe','model','regime','condition']
    assert len(f)==160 and len(q)==40 and not f.duplicated(dims).any()
    assert (t.entry.str[:10]<='2026-04-08').all()
    totals=t.groupby(dims).agg(n=('net','size'),net=('net','sum'),fees=('fees','sum')).reset_index()
    check=f.merge(totals,on=dims,how='left',suffixes=('','_ledger')).fillna(0)
    for field in ('n','net','fees'):
        assert (abs(check[field]-check[field+'_ledger'])<.011).all()
    matched=q.merge(quality[quality.model=='ridge'],on=['symbol','timeframe'],suffixes=('','_ridge'))
    assert len(matched)==40 and (matched.n==matched.n_ridge).all()
    assert (abs(matched['last']-matched.last_ridge)<1e-8).all()
    combined=pd.concat([baseline,f],ignore_index=True)
    combined.to_csv('foundation-combined.csv',index=False)
    matched.to_csv('foundation-forecast-comparison.csv',index=False)
    by=combined.groupby(['timeframe','model','regime','condition']).agg(
        net=('net','sum'),trades=('n','sum'),fees=('fees','sum'),max_dd=('dd','max'))
    by.to_csv('foundation-summary.csv')
    print(by.to_string())

if __name__=='__main__':main()

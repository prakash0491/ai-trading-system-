"""Compare Phase 6C trade quality and best-day sensitivity within each window."""
import numpy as np
import pandas as pd


def main():
    results = pd.read_csv('scenarios.csv')
    trades = pd.read_csv('trades.csv')
    trades['day'] = trades.entry.str[:10]
    keys = ['symbol','timeframe','model','regime','condition','variant','window']
    daily = trades.groupby(keys+['day']).net.sum()
    stats = daily.groupby(level=keys).agg(['size','max']).reset_index()
    out = results.merge(stats,on=keys,how='left',validate='1:1')
    out['days'] = out.pop('size').fillna(0).astype(int)
    out['without_best'] = out.net-out.pop('max').fillna(0).clip(lower=0)
    out['average_trade'] = out.net.div(out.n.replace(0,np.nan))
    reference = out[out.variant=='reference'][keys[:-2]+['window','net','n']]
    out = out.merge(reference,on=keys[:-2]+['window'],suffixes=('','_reference'),
                    validate='m:1')
    out['delta'] = out.net-out.net_reference
    out.round(4).to_csv('paired.csv',index=False)
    late = out[(out.window=='late') & out.model.isin(['chronos','timesfm','ridge','drift'])]
    signed = late.pivot(index=['symbol','model','timeframe','variant'],
                        columns='condition',values=['net','without_best','n'])
    print('Late cells positive under both conditions')
    print(signed.net.gt(0).all(axis=1).groupby(level='variant').sum())
    print('Late cells positive after removing the best day in each condition')
    print(signed.without_best.gt(0).all(axis=1).groupby(level='variant').sum())


if __name__ == '__main__':
    main()

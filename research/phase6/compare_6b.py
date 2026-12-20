import pandas as pd

def compare():
    panels = []
    for stage in ('audit', 'isolate', 'margin', 'forward', 'forward_margin'):
        frame = pd.read_csv(stage+'-results.csv')
        trades = pd.read_csv(stage+'-trades.csv')
        keys = ['symbol','model','timeframe','regime','condition']
        totals = trades.groupby(keys).agg(count=('net','size'), pnl=('net','sum'),
                                          charges=('fees','sum')).reset_index()
        check = frame.merge(totals, how='outer', on=keys, validate='1:1').fillna(0)
        if (len(check) != 350 or (check.n != check['count']).any() or
                (check.net-check.pnl).abs().max() > .001 or
                (check.fees-check.charges).abs().max() > .001):
            raise ValueError(stage+' ledger mismatch')
        panels.append(frame)
        trades.groupby(['model','timeframe','regime','condition','reason']).agg(
            n=('net','size'), net=('net','sum'), fees=('fees','sum'),
            slippage=('slip','sum')).round(2).to_csv(stage+'-exits.csv')
    all_rows = pd.concat(panels)
    all_rows['gross'] = all_rows.net + all_rows.fees
    out = all_rows.groupby(['model','timeframe','regime','policy','condition']).agg(
        n=('n','sum'), net=('net','sum'), gross=('gross','sum'),
        fees=('fees','sum'), worst_dd_pct=('dd','max')).round(3)
    out.to_csv('comparison.csv')
    pairs = all_rows.pivot(index=['symbol','model','timeframe','regime'],
                           columns=['policy','condition'], values=['net','n'])
    pairs.columns = ['_'.join(c) for c in pairs.columns]
    for c in ('base','stress'):
        pairs['delta_'+c] = pairs['net_margin_'+c]-pairs['net_audit_'+c]
        pairs['forward_delta_'+c] = pairs['net_forward_margin_'+c]-pairs['net_forward_'+c]
    pairs.round(2).to_csv('paired.csv')


if __name__ == '__main__':
    compare()

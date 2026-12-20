"""Audit saved paper decisions and test sensitivity to the best trading day."""
from pathlib import Path

import pandas as pd

KEY = ['symbol', 'timeframe', 'model', 'regime', 'condition']


def validate(trades, grid):
    if (not trades.entry.str[:10].between('2025-11-07', '2026-04-08').all()
            or not trades.entry.str[:10].eq(trades.exit.str[:10]).all()
            or not trades.entry.lt(trades.exit).all()
            or trades.duplicated(KEY+['entry']).any()
            or not trades.quantity.gt(0).all() or not trades.fees.ge(0).all()):
        raise ValueError('invalid trade')
    daily = trades.groupby(KEY+[trades.entry.str[:10].rename('day')]).net.agg(['sum','size'])
    if daily['size'].max() > 2:
        raise ValueError('daily trade cap')
    daily = daily.reset_index()
    daily['first'] = daily['sum'].where(daily.day <= '2026-02-06', 0)
    daily['second'] = daily['sum']-daily['first']
    stats = daily.groupby(KEY).agg(days=('day','size'), best=('sum','max'),
                                   first=('first','sum'), second=('second','sum'))
    out = grid.merge(stats.reset_index(), how='left', on=KEY, validate='1:1').fillna(0)
    out['without_best'] = out.net - out.best.clip(lower=0)
    if (out.net-out['first']-out['second']).abs().max() > .001:
        raise ValueError('split reconciliation')
    return out


def review(stage):
    trades = pd.read_csv(stage+'-trades.csv')
    grid = pd.read_csv(stage+'-results.csv')
    stats = validate(trades, grid)
    counts = []
    for symbol in grid.symbol.unique():
        events = pd.read_csv(Path(f'{stage}-{symbol}.csv.gz'))
        if not events.timestamp.str[:10].between('2025-11-07','2026-04-08').all():
            raise ValueError('event out of range')
        for action, field in [('BUY','entry'), ('SELL','exit')]:
            actual = events[events.action == action].rename(columns={'timestamp':field})
            expected = trades[trades.symbol == symbol]
            cols = KEY+[field]+(['reason'] if field == 'exit' else [])
            pd.testing.assert_frame_equal(actual[cols].sort_values(cols).reset_index(drop=True),
                                          expected[cols].sort_values(cols).reset_index(drop=True))
        counts.append(events.groupby(KEY+['action','reason']).size().rename('count').reset_index())
    stats.round(4).to_csv(stage+'-sensitivity.csv', index=False)
    pd.concat(counts).to_csv(stage+'-decisions.csv', index=False)
    print(stage, 'verified', len(trades), 'trades', flush=True)


if __name__ == '__main__':
    for name in ('audit','isolate','margin','forward','forward_margin'):
        review(name)

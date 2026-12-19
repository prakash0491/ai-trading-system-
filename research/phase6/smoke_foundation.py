import pandas as pd
import numpy as np
import torch
from app.config import Settings
from app.backtesting.engine import BacktestEngine
from next import bars
torch.set_num_threads(2)
engine=BacktestEngine(Settings(_env_file=None,PAPER_TRADING=True,ENVIRONMENT='paper'))
assert engine.chronos.load_model() and engine.timesfm.load_model()
engine.timesfm.model.global_batch_size=4
raw=pd.read_csv('RELIANCE.csv',index_col='date',parse_dates=True).tz_localize('Asia/Kolkata').loc['2025-05-01':'2025-11-07'].between_time('09:15','15:29')
for tf in (5,15,30,60):
    x=bars(raw,tf).close.to_numpy()[-512:]
    assert len(x)==512
    h=60//tf
    c=engine.chronos.forecast(x,prediction_length=h)
    t=engine.timesfm.forecast(x,prediction_length=h)
    for v in (c,t):
        assert v and v['prediction_length']==h and v['last_price']==x[-1]
        qs=np.asarray([v['quantiles'][k] for k in ('q10','q50','q90')])
        assert qs.shape==(3,h) and (np.diff(qs,axis=0)>=0).all()
    print(tf,'minutes, horizon',h,'passed for both models',flush=True)

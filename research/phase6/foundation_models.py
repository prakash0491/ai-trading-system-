"""Batch offline foundation forecasts on the expanded Phase 6 grid."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import next as research
from app.backtesting.engine import BacktestEngine
from app.config import Settings

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--only',choices=('RELIANCE','HDFCBANK','ICICIBANK','INFY','TCS'))
    args=parser.parse_args()
    torch.set_num_threads(5)
    engine=BacktestEngine(Settings(_env_file=None,PAPER_TRADING=True,ENVIRONMENT='paper'))
    assert engine.chronos.load_model() and engine.timesfm.load_model()
    engine.timesfm.model.global_batch_size=32
    cache=Path('foundation-cache')
    cache.mkdir(exist_ok=True)
    def forecast(raw,start,stop,quality,symbol):
        predictions={}
        for tf in (5,15,30,60):
            b=research.bars(raw,tf)
            horizon=60//tf
            close=b.close.to_numpy()
            days=b.index.strftime('%Y-%m-%d')
            actual=b.close.groupby(b.index.normalize()).shift(-horizon)
            sample=np.flatnonzero((days>=start)&(days<=stop)&actual.notna())
            assert len(sample)>0 and sample[0]>=511 and days[sample[-1]]<='2026-04-08'
            digest=hashlib.sha256(close.tobytes()+b.index.asi8.tobytes()).hexdigest()[:16]
            for label in ('chronos','timesfm'):
                path=cache/f'{symbol}-{tf}-{label}-{digest}.csv'
                chunks=[]
                partial=path.with_suffix('.partial')
                if path.exists():
                    frame=pd.read_csv(path)
                    chunks=frame.to_numpy().tolist()
                elif partial.exists():
                    chunks=pd.read_csv(partial).to_numpy().tolist()
                assert len(chunks)<=len(sample)
                with torch.inference_mode():
                    for start_at in range(len(chunks),len(sample),64):
                        ix=sample[start_at:start_at+64]
                        contexts=[close[i-511:i+1].copy() for i in ix]
                        if label=='chronos':
                            values=engine.chronos.forecast_batch(contexts,prediction_length=horizon)
                            assert all(v is not None for v in values)
                            q=np.asarray([[v['quantiles'][k][-1] for k in ('q10','q50','q90')] for v in values])
                        else:
                            point,full=engine.timesfm.model.forecast(horizon=horizon,inputs=contexts)
                            assert full.shape==(len(ix),horizon,10) and np.allclose(point,full[:,:,5])
                            q=full[:,-1,:][:,[1,5,9]]
                        assert np.isfinite(q).all() and (q>0).all() and (np.diff(q,axis=1)>=0).all()
                        chunks.extend(q.tolist())
                        temp=partial.with_suffix('.tmp')
                        pd.DataFrame(chunks,columns=['q10','q50','q90']).to_csv(temp,index=False)
                        temp.replace(partial)
                        if start_at%512==0:print(symbol,tf,label,len(chunks),len(sample),flush=True)
                if partial.exists():partial.replace(path)
                frame=pd.DataFrame(chunks,columns=['q10','q50','q90'],index=b.index[sample]+pd.Timedelta(minutes=tf))
                truth=actual.iloc[sample].to_numpy()
                prices=close[sample]
                median=frame.q50.to_numpy()
                quality.append(dict(symbol=symbol,timeframe=tf,model=label,n=len(sample),mae=np.abs(median-truth).mean(),
                    last=np.abs(prices-truth).mean(),hit=(np.sign(median-prices)==np.sign(truth-prices)).mean(),
                    coverage=((frame.q10.to_numpy()<=truth)&(truth<=frame.q90.to_numpy())).mean()))
                frame['price']=prices
                frame['expected']=median
                frame['gate']=(median-prices)>=.3*(frame.q90-frame.q10)/2.56
                predictions[(tf,label)]=frame
            print(symbol,tf,'forecast checks passed',flush=True)
        return predictions
    research.forecasts=forecast
    research.run(args.only,output_prefix='foundation',controls=False)

if __name__=='__main__':run()

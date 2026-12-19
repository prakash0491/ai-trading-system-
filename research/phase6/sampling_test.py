"""Check time alignment and that later price changes leave prior forecasts intact."""
from pathlib import Path
import pandas as pd
from next import forecasts,bars

def main():
    data=pd.read_csv('RELIANCE.csv',index_col='date',parse_dates=True).tz_localize('Asia/Kolkata').loc['2025-08-01':'2025-11-11'].between_time('09:15','15:29')
    cutoff=pd.Timestamp('2025-11-10 12:00',tz='Asia/Kolkata')
    changed=data.copy()
    changed.loc[cutoff:,['open','high','low','close']]*=1.2
    a=forecasts(data,'2025-11-07','2025-11-11',[],'RELIANCE')
    b=forecasts(changed,'2025-11-07','2025-11-11',[],'RELIANCE')
    for k in a:
        pd.testing.assert_frame_equal(a[k].loc[:cutoff],b[k].loc[:cutoff])
        day=data.loc['2025-11-07']
        resolution=k[0]
        r=bars(day,resolution)
        assert r.index[0].strftime('%H:%M')=='09:15'
        assert r.iloc[0].close==day.iloc[resolution-1].close
        assert r.iloc[0].volume==day.iloc[:resolution].volume.sum()
    print('Eight configurations passed closed-bar alignment and future-price perturbation checks')

if __name__ == "__main__":
    main()

"""No exchange connections, credentials or historical archives needed."""
import json
import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app import paper_trial as trial
from app.config import Settings
from app.paper_learning import analyze, diagnose, forecast_errors
from app.paper_monitor import publish
from app.trading.journal import encode


def settings():
    return Settings(_env_file=None, ENVIRONMENT='paper', PAPER_TRADING=True,
                    INITIAL_CAPITAL=100000, MAX_RISK_PER_TRADE=250, DAILY_LOSS_LIMIT=500)


def sample():
    sessions = pd.bdate_range('2030-01-07', periods=24, tz=trial.ZONE)
    index = pd.DatetimeIndex([stamp for d in sessions for stamp in
                              pd.date_range(d+pd.Timedelta('9h15min'), periods=72, freq='5min')])
    rng = np.random.default_rng(11)
    close = 900 + rng.normal(0, 2, len(index)).cumsum()
    return pd.DataFrame(dict(open=close-.5, high=close+1, low=close-1,
                             close=close, volume=20000), index=index)


def test_causal_update_and_freeze():
    data = sample()
    result = analyze(data,settings())
    assert len(result['versions'])==5
    assert result['evaluation_days']==4
    assert result['versions'][0]['net']['weights'] != result['versions'][-1]['net']['weights']
    assert all(row['trained_through']<row['date'] for row in result['daily'])
    assert result['status']=='SHADOW_ONLY'
    assert json.loads(encode(result))['books']['ema']['trades']>0
    for book in result['books'].values():
        assert round(sum(t['pnl'] for t in book['ledger']),2)==book['net']
    changed = data.copy()
    changed.iloc[-72:, :4] *= 1.05
    later = analyze(changed,settings())
    assert later['versions'][:-1]==result['versions'][:-1]
    assert later['daily'][:-1]==result['daily'][:-1]
    assert later['versions'][-1]!=result['versions'][-1]
    checkpoint = result['versions'][0]
    frozen = analyze(data,settings(),checkpoint['through'])
    assert all(d['version']==checkpoint['version'] for d in frozen['daily'])
    assert frozen['daily'][0]==result['daily'][0]
    with pytest.raises(ValueError):
        analyze(data.iloc[:-1], settings())


def test_cost_and_gap_attribution():
    trade = SimpleNamespace(pnl=-4, transaction_costs=3, gross_pnl=-1, slippage=2,
                            exit_reason='TIMEOUT', stop_loss=950, exit_price=987)
    assert diagnose([trade])['loss_counts']=={'costs_reversed_gain':1}
    trade.exit_reason='STOP_LOSS'
    trade.slippage=0
    trade.exit_price=940
    assert diagnose([trade])['loss_counts']=={'adverse_price':1,'gap_through_stop':1}


def test_calibration_uses_completed_days_only():
    data=sample()
    records=[]
    for when in data.index[::72]:
        actual=data.at[when+11*trial.STEP,'close']
        records.append(dict(cutoff=when.isoformat(),horizon=12,model='chronos',
                            last=actual-1,q10=actual-3,q90=actual+3,q50=actual+2))
    error=forecast_errors(records,data)['chronos']
    assert error['corrected_n']==14 and error['corrected_mae']==0
    assert error['raw_matched_mae']==2 and error['next_bias_adjustment']==-2


def test_failed_capture_rolls_back_both_databases(tmp_path, monkeypatch):
    first=sample().index[0]
    monkeypatch.setattr(trial,'now',lambda:first)
    db=sqlite3.connect(tmp_path/'trial.sqlite')
    trial.initialize(db,settings(),'CASH',[str(first.date())])
    journal=tmp_path/'paper.sqlite'
    db.execute("CREATE TRIGGER fail BEFORE INSERT ON arrivals BEGIN SELECT RAISE(ABORT,'fault'); END")
    row=dict(timestamp=first.isoformat(),symbol='RELIANCE',open=900,close=901,high=902,
             low=899,bid=900,ask=900.1,volume=10000)
    monkeypatch.setattr(trial,'now',lambda:first+trial.STEP)
    with pytest.raises(sqlite3.IntegrityError):
        trial.capture(db,settings(),journal,row)
    assert not trial.read_events(db)
    with sqlite3.connect(journal) as ledger:
        assert not ledger.execute("SELECT name FROM sqlite_master WHERE name='events'").fetchall()
    ledger.close()
    db.execute('DROP TRIGGER fail')
    trial.capture(db,settings(),journal,row)
    db.close()
    page=publish(tmp_path,settings())
    assert 'Learning paused' in page.read_text(encoding='utf-8')
    assert page.with_suffix('.json').exists()
    assert (page.parent/'latest.html').read_bytes()==page.read_bytes()


def test_low_budget_still_learns_prices():
    result=analyze(sample(),Settings(_env_file=None,INITIAL_CAPITAL=1000,MAX_RISK_PER_TRADE=20))
    assert result['versions'][-1]['net'] is None
    assert result['versions'][-1]['return_bp']['n']>0
    assert result['books']['learned']['trades']==0
    assert result['opportunities']['infeasible']>0


def test_closed_trade_learning_is_lagged_and_counts_false_alarms():
    from app.paper_learning import trade_feedback
    dates = pd.bdate_range('2030-01-07', periods=32).strftime('%Y-%m-%d').tolist()
    trades = [SimpleNamespace(entry_timestamp=d+'T10:00:00+05:30',
                              exit_timestamp=d+'T10:30:00+05:30',
                              transaction_costs=3., slippage=1.,
                              exit_reason='TIMEOUT', pnl=-10.) for d in dates]
    trades[30].pnl = 5.
    feedback = trade_feedback(trades, dates)
    assert not any(r['flagged_before_entry'] for r in feedback['decisions'][:30])
    assert feedback['decisions'][30]['flagged_before_entry']
    assert feedback['flagged_winners']==1 and feedback['flagged_losses']==1
    assert feedback['flagged_net']==-5.
    assert not feedback['periods']['midday']['flag']


def test_completed_trial_publishes_daily_checkpoint(tmp_path, monkeypatch):
    data = sample().iloc[:72]
    first = data.index[0]
    monkeypatch.setattr(trial, 'now', lambda: first)
    db = sqlite3.connect(tmp_path/'trial.sqlite')
    config = settings()
    trial.initialize(db,config,'CASH',[str(first.date())])
    for stamp, bar in data.iterrows():
        monkeypatch.setattr(trial,'now',lambda: stamp+trial.STEP)
        trial.capture(db,config,tmp_path/'paper.sqlite',dict(
            **bar.to_dict(), timestamp=stamp.isoformat(), symbol='RELIANCE',
            bid=bar.close-.05, ask=bar.close+.05))
    db.close()
    page = publish(tmp_path,config)
    result = json.loads(page.with_suffix('.json').read_text(encoding='utf-8'))
    assert result['complete_sessions']==1
    assert result['learning']['sessions']==1
    assert result['learning']['evaluation_days']==0
    assert result['learning']['status']=='SHADOW_ONLY'
    assert result['authorization']=='PAPER_ONLY'
    assert publish(tmp_path,config)==page

import sqlite3
import pandas as pd
import pytest
from app import paper_trial as trial
from app.config import Settings


@pytest.fixture
def setup(tmp_path, monkeypatch):
    db = sqlite3.connect(':memory:')
    settings = Settings(_env_file=None, ENVIRONMENT='paper', PAPER_TRADING=True)
    start = pd.Timestamp('2030-01-07 09:15', tz=trial.ZONE)
    monkeypatch.setattr(trial, 'now', lambda: start)
    trial.initialize(db, settings, 'CASH', ['2030-01-07'])
    yield db, settings, tmp_path/'paper.sqlite', start
    db.close()


def bar(start):
    return dict(timestamp=start.isoformat(), symbol='RELIANCE', open=1400,
                low=1398, high=1402, close=1401, volume=10000, bid=1400, ask=1400.2)


def test_forward_day(setup, monkeypatch):
    db, settings, path, start = setup
    for i in range(72):
        stamp = start + i*trial.STEP
        monkeypatch.setattr(trial, 'now', lambda: stamp+trial.STEP)
        trial.capture(db, settings, path, bar(stamp))
    report = trial.review(db, settings, path)
    assert report['complete_sessions']==1
    assert report['daily'][0]['cash']==settings.INITIAL_CAPITAL
    assert report['weekly']['2030-W02']['trades']==0
    assert 'Independent replay divergence' not in report['blockers']
    assert 'Zero feasible modeled trades' in report['blockers']
    assert not report['live_authorized']


def test_policy_and_timestamp(setup, monkeypatch):
    db, settings, path, start = setup
    with pytest.raises(ValueError):
        trial.capture(db, settings, path, bar(start))
    monkeypatch.setattr(trial,'now',lambda:start+trial.STEP+pd.Timedelta(seconds=31))
    with pytest.raises(ValueError):
        trial.capture(db, settings, path, bar(start))
    with pytest.raises(ValueError):
        trial.review(db,settings.model_copy(update={'INITIAL_CAPITAL':5000}),path)


def test_suspension(setup, monkeypatch):
    db, settings, path, start = setup
    monkeypatch.setattr(trial,'now',lambda:start+trial.STEP)
    data=bar(start)
    data['ask']=1410
    assert trial.capture(db,settings,path,data)['suspended']
    assert 'Suspended' in trial.review(db,settings,path)['blockers']
    monkeypatch.setattr(trial,'now',lambda:start+2*trial.STEP)
    with pytest.raises(ValueError):
        trial.capture(db,settings,path,bar(start+trial.STEP))


def test_monitor_is_paper_only(tmp_path, monkeypatch):
    from app.paper_monitor import monitor
    settings = Settings(_env_file=None, ENVIRONMENT='paper', PAPER_TRADING=True)
    start = pd.Timestamp('2030-01-07 09:15', tz=trial.ZONE)
    monkeypatch.setattr(trial, 'now', lambda: start)
    db = sqlite3.connect(tmp_path/'trial.sqlite')
    trial.initialize(db, settings, 'CASH', ['2030-01-07'])
    monkeypatch.setattr(trial, 'now', lambda: start+trial.STEP)
    path = tmp_path/'paper.sqlite'
    trial.capture(db, settings, path, bar(start))
    db.close()
    previous = path.read_bytes()
    result = monitor(tmp_path,settings)
    assert result['requires_review'] and result['authorization']=='PAPER_ONLY'
    assert result['weekly']['2030-W02']['spread_mean_bp']>0
    assert result['complete_sessions']==0
    assert path.read_bytes()==previous

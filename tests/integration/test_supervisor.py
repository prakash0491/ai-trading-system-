from types import SimpleNamespace
import sqlite3

import pandas as pd
import pytest

from app.config import Settings
from app.economics import Fees
from app.risk.risk_engine import RiskEngine
from app.strategy.signal_engine import SignalResult
from app.trading.journal import Journal

T = pd.Timestamp("2024-01-15 10:00", tz="Asia/Kolkata")
STEP = pd.Timedelta(minutes=5)
BAR = SimpleNamespace(open=100., high=101., low=99., close=100., volume=10000)
SIGNAL = SignalResult("LONG", "fixture", .9, {}, {"atr": 1, "volume": 10000}, None, None, None)


def journal(path, **kw):
    cfg = Settings(INITIAL_CAPITAL=100000, MAX_RISK_PER_TRADE=500, **kw)
    return Journal(path, cfg, Fees(), "fixture")


def test_budget_and_period_latches():
    r = RiskEngine(Settings(INITIAL_CAPITAL=100000, MAX_RISK_PER_TRADE=500, DAILY_LOSS_LIMIT=1000))
    r.advance(T)
    assert r.budget() == 250
    r.observe(99500)
    assert r.day_halt and not r.budget()
    r.advance(T+pd.Timedelta(days=1))
    assert r.budget() == 250
    r.observe(99000)
    r.advance(T+pd.Timedelta(days=2))
    assert r.week_halt and not r.budget()
    r.advance(T+pd.Timedelta(days=7))
    assert r.budget() == 250
    r.observe(110000)
    r.observe(106700)
    r.advance(T+pd.Timedelta(days=14))
    assert r.locked and not r.budget()


def test_session_limit_and_open_risk():
    r = RiskEngine(Settings())
    r.advance(T)
    assert r.budget() == 2.50
    r.record_trade_open()
    assert not r.budget()
    r.record_trade_close(-1)
    assert 0 < r.budget() < 2.5
    r.record_trade_open()
    r.record_trade_close(-1)
    assert r.losses == 2 and r.day_halt and not r.budget()


def test_recovery_and_unresolved_halt(tmp_path):
    path = tmp_path/"paper.db"
    j = journal(path)
    j.bar(T, BAR)
    j.signal(SIGNAL)
    j.close()
    j = journal(path)
    j.bar(T+STEP, BAR)
    assert j.book.position and j.book.risk_engine.open_positions == 1
    j.halt(T+2*STEP)
    j.close()
    j = journal(path)
    assert j.book.position and j.book.risk_engine.locked
    j.bar(T+2*STEP, SimpleNamespace(**(vars(BAR) | {"volume": 0})))
    assert j.book.position and j.book.decisions[-1]["action"] == "ALERT"
    j.bar(T+3*STEP, BAR)
    assert not j.book.position and len(j.book.trades) == 1
    assert j.book.trades[0].exit_reason == "RISK_HALT"
    j.signal(SIGNAL)
    assert not j.book.pending
    trades = j.book.trades
    j.close()
    j = journal(path)
    assert j.book.trades == trades and not j.book.position
    j.close()
    with pytest.raises(ValueError, match="configuration"):
        journal(path, MAX_HOLDING_CANDLES=4)


def test_duplicate_and_storage_failure(tmp_path):
    path = tmp_path/"paper.db"
    j = journal(path)
    j.bar(T, BAR)
    with pytest.raises(ValueError):
        j.bar(T, BAR)
    with pytest.raises(RuntimeError):
        j.signal(SIGNAL)
    j.close()
    j = journal(path)
    assert j.count == 1
    j.db.execute("PRAGMA query_only=ON")
    with pytest.raises(sqlite3.OperationalError):
        j.signal(SIGNAL)
    assert j.failed and not j.book.pending
    j.close()


def test_concurrent_writer_fails_closed(tmp_path):
    path = tmp_path/"paper.db"
    a, b = journal(path), journal(path)
    a.bar(T, BAR)
    with pytest.raises(sqlite3.IntegrityError):
        b.bar(T, BAR)
    assert b.failed
    a.close()
    b.close()

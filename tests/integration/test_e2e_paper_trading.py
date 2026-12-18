"""Execution tests use an explicit large fictional budget to exercise non-zero fills."""
from types import SimpleNamespace
import pandas as pd
import pytest
from app.config import Settings
from app.economics import Fees, money
from app.risk.risk_engine import RiskEngine
from app.strategy.signal_engine import SignalResult
from app.trading.paper_trader import PaperTrader

T = pd.Timestamp("2024-01-15 10:00", tz="Asia/Kolkata")
STEP = pd.Timedelta(minutes=5)


def bar(o=100, h=100, l=100, c=100, v=10000):
    return SimpleNamespace(open=o, high=h, low=l, close=c, volume=v)


def signal(side="LONG"):
    return SignalResult(side, "fixture", .9, {}, {"atr": 1, "volume": 10000}, None, None, None)


def book(**kwargs):
    s = Settings(INITIAL_CAPITAL=100000, MAX_RISK_PER_TRADE=200, DAILY_LOSS_LIMIT=400, **kwargs)
    trader = PaperTrader(RiskEngine(s))
    trader.on_bar(T, bar(h=120, l=80))
    trader.queue(signal())
    return trader


@pytest.mark.parametrize("second,reason", [
    (bar(h=110, l=90), "STOP_LOSS"), (bar(h=110), "TARGET_HIT"),
    (bar(l=98), "STOP_LOSS")])
def test_fill_and_accounting(second, reason):
    b = book()
    assert b.position is None and not b.trades
    b.on_bar(T+STEP, second)
    t, = b.trades
    assert t.entry_timestamp == (T+STEP).isoformat()
    assert t.exit_reason == reason
    assert t.transaction_costs == money(t.entry_fee+t.exit_fee) > 0
    assert t.pnl == money(t.gross_pnl-t.transaction_costs)
    assert b.equity_curve[-1]["equity"] == money(100000+t.pnl)
    assert b.risk_engine.open_positions == 0
    assert b.risk_engine.daily_pnl == t.pnl
    assert (t.pnl > 0) == (reason == "TARGET_HIT")


def test_gap_stop_and_open_loss():
    b = book()
    b.on_bar(T+STEP, bar(l=99, c=99))
    assert b.position and not b.trades
    assert b.equity_curve[-1]["drawdown"] > 0
    b.on_bar(T+2*STEP, bar(o=90, l=89))
    t, = b.trades
    assert t.exit_price < 90 < t.stop_loss


@pytest.mark.parametrize("count", [1, 5, 12, 13])
def test_timeout(count):
    b = book(MAX_HOLDING_CANDLES=count)
    for i in range(1, count+1):
        assert not b.trades
        b.on_bar(T+i*STEP, bar())
    trade, = b.trades
    assert trade.exit_reason == "TIMEOUT"
    assert trade.holding_minutes == 5*count


def test_risk_resets_not_capital():
    b = book()
    b.on_bar(T+STEP, bar(h=110))
    wealth = b.risk_engine.capital
    assert wealth > 100000 and b.risk_engine.trades_today == 1
    b.on_bar(T+pd.Timedelta(days=1), bar())
    assert b.risk_engine.trades_today == b.risk_engine.daily_pnl == 0
    assert b.risk_engine.capital == wealth


def test_duplicate_short_and_missing_fill():
    b = book()
    b.on_bar(T+STEP, bar(v=0))
    assert not b.position
    with pytest.raises(ValueError):
        b.on_bar(T+STEP, bar())
    b.queue(signal("SHORT"))
    assert not b.pending
    b.queue(signal())
    b.on_bar(T+3*STEP, bar())
    assert not b.position


def test_exit_without_liquidity_stays_open():
    b = book()
    b.on_bar(T+STEP, bar())
    b.on_bar(T+2*STEP, bar(v=0), terminal=True)
    assert b.position and not b.trades
    b.on_bar(T.replace(hour=15, minute=20), bar())
    assert b.trades[0].exit_reason == "LATE_EXIT"


def test_end_and_cash():
    b = book()
    b.on_bar(T+STEP, bar(), terminal=True)
    assert b.trades[0].exit_reason == "END_OF_DATA"
    assert b.equity_curve[-1]["equity"] == b.risk_engine.capital < 100000
    assert Fees.zero().charge(100, 1, "SELL") == 0


def test_volume_limit_uses_only_completed_history():
    trader = book()
    trader.pending[1].technical_indicators["volume"] = 500
    trader.on_bar(T+STEP, bar(v=99999))
    assert trader.position.quantity == 5

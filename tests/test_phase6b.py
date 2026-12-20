from types import SimpleNamespace

import pytest

from research.phase6.diagnose import GapFees, hurdle, require


def decision(price, target, atr=10, volume=50000, budget=250):
    signal = SimpleNamespace(technical_indicators=dict(atr=atr, volume=volume))
    risk = SimpleNamespace(budget=lambda: budget, capital=100000)
    return hurdle(price, target, signal, risk, GapFees())


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0, -1])
def test_invalid_market_inputs(value):
    assert decision(1000, 1050, atr=value) == 'invalid inputs'
    assert decision(1000, 1050, volume=value) == 'invalid inputs'


def test_economics():
    assert decision(1000, 1000.5) == 'below slippage'
    assert decision(1000, 1020, budget=0) == 'decision economics or risk'
    assert decision(1000, 1020, volume=1) == 'decision economics or risk'
    assert decision(1000, 1005) == 'insufficient margin'
    assert decision(1000, 1020) is None


def test_guard():
    with pytest.raises(ValueError):
        require(False, 'bad data')

def test_calendar_rejects_later_dates(tmp_path):
    from research.phase6.diagnose import calendar
    import pandas as pd

    dates = pd.bdate_range(end='2025-11-07', periods=253).strftime('%Y-%m-%d').tolist()
    (tmp_path / 'sessions.txt').write_text('\n'.join(dates + ['2026-04-09']))
    with pytest.raises(ValueError, match='calendar'):
        calendar(tmp_path)


def test_atr_caps_target():
    assert decision(1000, 1200, atr=.1) == 'below slippage'

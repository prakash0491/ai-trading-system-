import pandas as pd

from research.phase6.phase6e import STRESSES, confirmation


def test_confirmation_uses_closed_same_day_forecast():
    index = pd.to_datetime(['2026-02-02 10:00','2026-02-02 10:30'])
    frame = pd.DataFrame({'price':[100,100],'expected':[101,99]},index=index)
    assert not confirmation(frame,pd.Timestamp('2026-02-02 09:59'))
    assert confirmation(frame,pd.Timestamp('2026-02-02 10:29'))
    assert not confirmation(frame,pd.Timestamp('2026-02-02 10:30'))
    assert not confirmation(frame.iloc[:1],pd.Timestamp('2026-02-02 11:00'))
    assert not confirmation(frame,pd.Timestamp('2026-02-03 09:30'))


def test_stress_changes_delay_and_slippage_independently():
    delay, slip = STRESSES['base']
    stress_delay, stress_slip = STRESSES['stress']
    assert stress_delay == delay+1
    assert stress_slip == slip*2
    assert STRESSES['delay_only'] == (stress_delay,slip)
    assert STRESSES['slippage_only'] == (delay,stress_slip)
    assert STRESSES['wide_slippage'] == (stress_delay,stress_slip*2)

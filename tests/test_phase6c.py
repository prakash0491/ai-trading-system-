import pandas as pd

from research.phase6.phase6c import confidence, ranking, regime


def test_calibration_uses_only_earlier_sessions():
    index = pd.to_datetime(['2026-01-05 10:00', '2026-01-05 11:00',
                            '2026-01-06 10:00'])
    frame = pd.DataFrame({'expected': 100.2, 'price':100.}, index=index)
    labels = index + pd.Timedelta(minutes=55)
    close = pd.Series([101., 102., 99.], index=labels)
    result = confidence(frame,close)
    assert result[index[0]] == result[index[1]] == (.5,0)
    assert result[index[2]] == (7/12,2)
    close.iloc[-1] = 500
    assert confidence(frame,close) == result


def test_selection_waits_for_prior_results_and_can_select_cash():
    days = ['2026-01-05','2026-01-06','2026-01-07']
    records = [{'timeframe':15,'condition':'base','model':'drift','entry':day,'net':value}
               for day,value in zip(days,[1,-10,100]) for _ in range(5)]
    result = ranking(pd.DataFrame(records),days)
    assert (15,'base',days[0]) not in result
    assert result[15,'base',days[1]] == 'drift'
    assert result[15,'base',days[2]] == 'cash'


def test_regime_history_is_prefix_invariant():
    returns = pd.Series([.001,-.002,.002]*100)
    assert regime(returns).iloc[:280].equals(regime(returns.iloc[:280]))

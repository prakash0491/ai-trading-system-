import pandas as pd

from research.phase6.phase6d import candidates


def test_combinations_require_matched_forecasts_and_agreement():
    idx = pd.date_range('2026-01-05 10:00',periods=3,freq='5min')
    known = {}
    for tf in (5,15,30,60):
        for model,values in [('ridge',[110,90,110]),('drift',[103,94,105]),
                             ('timesfm',[120,120,float('nan')]),('chronos',[90,110,120])]:
            known[tf,model] = pd.DataFrame(dict(price=100.,expected=values),index=idx)
    result = {(tf,m):v for tf,m,_,v in candidates(known)}
    assert result[5,'contrarian'].tolist() == [97,106,95]
    assert result[5,'foundation_mean'].tolist() == [105,115]
    assert result[5,'ridge_timesfm_mean'].tolist() == [115,105]
    assert result[5,'ridge_timesfm_agree'].dropna().to_dict() == {idx[0]:110}

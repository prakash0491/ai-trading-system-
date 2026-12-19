"""Reproduce the RELIANCE development check from the existing Phase 6 local study."""
from pathlib import Path
import json
import pandas as pd
from app.config import Settings
from app.paper_learning import analyze
from app.paper_dashboard import render
from app.trading.journal import encode


def main():
    repo = Path(__import__('app').__file__).resolve().parents[1]
    study = repo/'paper-output'/'phase6-reliance-729f002'
    # Consume just the previously evaluated range. Never read the reserve.
    data = pd.read_csv(study/'bars.csv', nrows=377*72, index_col=0, parse_dates=True)
    data = data.iloc[252*72:]
    assert len(data)==125*72 and str(data.index[-1].date())=='2026-05-13'
    settings = Settings(_env_file=None, ENVIRONMENT='paper', PAPER_TRADING=True,
                        INITIAL_CAPITAL=100000, MAX_RISK_PER_TRADE=250, DAILY_LOSS_LIMIT=500)
    learning = analyze(data, settings)
    payload = dict(development=True, symbol='RELIANCE', mode='Historical development',
                   status=learning['status'], complete_sessions=0, weekly={},
                   blockers=[], learning=learning, as_of='13 May 2026')
    saved = encode(payload)
    html = render(json.loads(saved), 'learning.json')
    output = Path('learning-check')
    output.mkdir(exist_ok=False)
    (output/'learning.json').write_text(saved,encoding='utf-8')
    (output/'report.html').write_text(html,encoding='utf-8')
    print(learning['evaluation_days'], learning['opportunities'], learning['errors_bp'])
    print(learning['blockers'])
    for key, stats in learning['books'].items():
        print(key, stats['trades'], stats['net'], stats['fees'], stats['max_dd_pct'])
    print(learning['paired_ci95'])


if __name__=='__main__':
    main()

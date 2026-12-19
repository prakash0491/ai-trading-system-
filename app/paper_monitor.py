"""Phase 8. Read-only operational monitoring and review evidence for paper trials."""
import argparse
import os
import tempfile
from hashlib import sha256
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3
import statistics

from app.config import Settings
from app.paper_trial import frame, header_for, read_events, review
from app.paper_learning import LearningUnavailable, analyze
from app.trading.journal import encode


def monitor(directory, settings, *, learn=False, freeze_after=None):
    with closing(sqlite3.connect((directory/'trial.sqlite').resolve().as_uri()+'?mode=ro',
                                 uri=True)) as db:
        db.execute('BEGIN')
        header = header_for(db, settings)
        observations = read_events(db)
        report = review(db, settings, directory/'paper.sqlite')
    report['policy'] = header['policy']['code']
    report['mode'] = header['policy']['mode']
    report['symbol'] = settings.SYMBOL
    report['authorization'] = 'PAPER_ONLY'
    if any(metrics['drift'] for metrics in report.get('forecast_quality', {}).values()):
        report['blockers'].append('Recent forecast error exceeds the prior mean by over 25%')
        report['status'] = 'OBSERVATION_ONLY'
    report['requires_review'] = bool(report['blockers'])
    report['future_review'] = ['independent authorization', 'account permissions and loss budget',
        'exchange and broker requirements', 'tax review', 'independent adapter test',
        'emergency access and manual exit procedure', 'order reconciliation']
    if not observations:
        return report
    report['as_of'] = observations[-1]['stamp']
    report['input_sha256'] = sha256(encode(observations).encode()).hexdigest()
    import pandas as pd
    by_week = defaultdict(list)
    for obs in observations:
        week = pd.Timestamp(obs['stamp']).strftime('%G-W%V')
        by_week[week].append(obs)
    baseline = None
    for week, rows in sorted(by_week.items()):
        summary = report['weekly'][week]
        mean_spread = statistics.mean(x['spread_bp'] for x in rows)
        if baseline is None:
            baseline = mean_spread
        summary['spread_mean_bp'] = mean_spread
        summary['spread_change_bp'] = mean_spread-baseline
        summary['latency_max_ms'] = max(x['latency_ms'] for x in rows)
        summary['spread_breaches'] = sum(x['spread_bp']>header['policy']['max_spread_bp'] for x in rows)
        summary['suspended_bars'] = sum(x['suspended'] for x in rows)
        summary['trades_per_session'] = summary['trades']/len({x['stamp'][:10] for x in rows})
        summary['fee_per_trade'] = summary['fees']/summary['trades'] if summary['trades'] else None
    if learn:
        # Account feasibility and statistical gates do not rule out learning from prices.
        invalid = (any(reason.startswith('Interrupted trial') for reason in report['blockers'])
                   or any(day['missing'] for day in report['daily'])
                   or any(e['bar']['volume'] <= 0 for e in observations)
                   or any(row['suspended'] for row in observations)
                   or any(reason in report['blockers'] for reason in (
                       'Journal mismatch', 'Independent replay divergence',
                       'Outstanding exposure or pending signal', 'Daily reconciliation pending',
                       'Execution or model alerts'))
                   or any(reason.startswith('Cash mismatch') for reason in report['blockers']))
        if invalid:
            report['learning_paused'] = 'Resolve incomplete or unreconciled paper observations'
        else:
            try:
                report['learning'] = analyze(frame(observations), settings, freeze_after)
            except LearningUnavailable as error:
                report['learning_paused'] = str(error)
                report['requires_review'] = True
            else:
                report['requires_review'] |= bool(report['learning']['blockers'])
    return report


def atomic_write(path, contents):
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     delete=False) as stream:
        stream.write(contents)
    os.replace(stream.name, path)


def publish(directory, settings, freeze_after=None):
    from app.paper_dashboard import render
    report = monitor(directory, settings, learn=True, freeze_after=freeze_after)
    root = directory/'reports'
    root.mkdir(exist_ok=True)
    payload = encode(report)
    version = sha256(payload.encode()).hexdigest()[:16]
    stem = report.get('as_of', 'empty')[:10]+'-'+version
    atomic_write(root/(stem+'.json'), payload)
    page = render(report, stem+'.json')
    atomic_write(root/(stem+'.html'), page)
    if freeze_after is None:
        atomic_write(root/'latest.html', page)
    return root/(stem+'.html')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--publish', action='store_true', help='Save the learning report and dashboard')
    parser.add_argument('--freeze-after', help='Replay a frozen earlier shadow checkpoint YYYY-MM-DD')
    args = parser.parse_args()
    settings = Settings(_env_file=None, ENVIRONMENT='paper', PAPER_TRADING=True)
    if args.publish:
        print(publish(args.directory, settings, args.freeze_after))
    elif args.freeze_after:
        parser.error('--freeze-after requires --publish')
    else:
        print(encode(monitor(args.directory, settings)))


if __name__=='__main__':
    main()

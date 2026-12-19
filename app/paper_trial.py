"""Capture contemporaneous five-minute observations and audit paper-only sessions."""
import argparse
from contextlib import contextmanager
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
import tempfile
from time import perf_counter

import pandas as pd

from app.backtesting.engine import BacktestEngine
from app.backtesting.research import interval
from app.config import Settings
from app.economics import Fees, money
from app.forward_rules import (ENTRY_DELAY, STRESS_DELAY, FIRST_ALLOWED, MAX_AGE_SECONDS,
                               MAX_LATENCY_MS, MAX_SPREAD_BP, check_observation)
from app.trading.journal import encode

ZONE = 'Asia/Kolkata'
STEP = pd.Timedelta(minutes=5)
FIELDS = ('open', 'high', 'low', 'close', 'volume', 'bid', 'ask')


def now():
    return pd.Timestamp.now(tz=ZONE)


def policy(settings, mode):
    source = Path(__file__).resolve().parent
    digest = sha256()
    for file in sorted(source.rglob('*.py')):
        digest.update(file.relative_to(source).as_posix().encode())
        digest.update(file.read_bytes())
    config = settings.model_dump(mode='json', exclude={
        key for key in type(settings).model_fields if key.startswith('ANGEL_')})
    return dict(code=digest.hexdigest(), mode=mode, settings=config,
                fees=asdict(Fees.forward()), max_spread_bp=MAX_SPREAD_BP, max_latency_ms=MAX_LATENCY_MS,
                delay_bars=ENTRY_DELAY, stress_delay_bars=STRESS_DELAY,
                max_age_seconds=MAX_AGE_SECONDS, min_sessions=60, max_drawdown_pct=3)


def initialize(db, settings, mode, calendar, *, source=None):
    if mode not in BacktestEngine.ALL_MODES or not settings.PAPER_TRADING:
        raise ValueError('Paper modes only')
    if settings.TIMEFRAME != 'FIVE_MINUTE':
        raise ValueError('Five-minute trial required')
    dates = [pd.Timestamp(x).date() for x in calendar]
    if not dates or dates != sorted(set(dates)) or any(d.weekday() >= 5 for d in dates):
        raise ValueError('Ordered unique ordinary session calendar required')
    if str(dates[0]) < FIRST_ALLOWED or pd.Timestamp(str(dates[0])+' 09:15', tz=ZONE) < now():
        raise ValueError('Historical sessions cannot start a forward trial')
    header = dict(policy=policy(settings, mode), dates=[str(d) for d in dates],
                  created=now().isoformat())
    if source is not None:
        header['source'] = source
    with db:
        db.execute('CREATE TABLE trial (header TEXT NOT NULL)')
        db.execute('CREATE TABLE arrivals (stamp TEXT PRIMARY KEY, payload TEXT NOT NULL)')
        db.execute('CREATE TABLE interruptions (reason TEXT PRIMARY KEY)')
        db.execute('INSERT INTO trial VALUES (?)', (encode(header),))


def header_for(db, settings):
    header = json.loads(db.execute('SELECT header FROM trial').fetchone()[0])
    if policy(settings, header['policy']['mode']) != header['policy']:
        raise ValueError('Frozen policy changed. Start a new paper trial')
    return header


def read_events(db):
    return [json.loads(payload) for payload, in db.execute(
        'SELECT payload FROM arrivals ORDER BY stamp')]


def frame(events):
    data = pd.DataFrame([e['bar'] for e in events])
    data.index = pd.DatetimeIndex([pd.Timestamp(e['stamp']) for e in events]).tz_convert(ZONE)
    return data


def snapshot(result):
    return dict(trades=[asdict(t) for t in result.trades], decisions=result.decisions,
                equity=result.equity_curve, risk=result.risk, pending=result.pending,
                exposure=result.exposure, unresolved=result.unresolved)


def run(engine, events, dates, journal=None):
    data = frame(events)
    opts = dict(sessions=set(dates), as_of=data.index[-1]+STEP, delay_bars=ENTRY_DELAY)
    if journal is None:
        return engine.run(data, **opts)
    return engine.resume(data, journal, **opts)


@contextmanager
def capture_transaction(db, journal):
    db.execute('ATTACH DATABASE ? AS paper', (str(journal),))
    try:
        for schema in ('main', 'paper'):
            mode = db.execute(f'PRAGMA {schema}.journal_mode').fetchone()[0]
            if mode in ('wal', 'off'):
                raise ValueError('Atomic trial capture needs SQLite rollback journals')
            db.execute(f'PRAGMA {schema}.synchronous=FULL')
        with db:
            db.execute('BEGIN IMMEDIATE')
            yield
    finally:
        db.execute('DETACH DATABASE paper')


def capture(db, settings, journal, row, *, engine=None, source=None, halt=False):
    arrival = now()
    header = header_for(db, settings)
    if source != header.get('source'):
        raise ValueError('Trial source changed')
    if source and (not row.get('quote_time') or not row.get('received')):
        raise ValueError('Missing contemporaneous timestamps')
    limits = header['policy']
    stamp = pd.Timestamp(row['timestamp'])
    if stamp.tzinfo is None:
        raise ValueError('Timezone required')
    stamp = stamp.tz_convert(ZONE)
    age = (arrival-stamp-STEP).total_seconds()
    if not 0 <= age <= limits['max_age_seconds'] or stamp < pd.Timestamp(header['created']):
        raise ValueError('Require a newly completed forward bar after trial creation')
    if str(stamp.date()) not in header['dates'] or not '09:15' <= stamp.strftime('%H:%M') <= '15:10':
        raise ValueError('Outside frozen trial calendar')
    values = {k: float(row[k]) for k in FIELDS}
    if not all(math.isfinite(x) for x in values.values()) or not 0 < values['bid'] <= values['ask']:
        raise ValueError('Invalid observation')
    if row['symbol'] != settings.SYMBOL:
        raise ValueError('Wrong symbol')
    ask = values.pop('ask')
    bid = values.pop('bid')
    spread = check_observation(row, stamp, arrival)
    event = dict(stamp=stamp.isoformat(), arrival=arrival.isoformat(),
                 bar=values, bid=bid, ask=ask, spread_bp=spread)
    if 'quote_time' in row:
        event['quote_time'] = pd.Timestamp(row['quote_time']).isoformat()
    if source:
        receipt = pd.Timestamp(row['received'])
        check_observation(row, stamp, receipt)
        if receipt > arrival:
            raise ValueError('Future observation receipt')
        event['source_digest'] = sha256(encode(row).encode()).hexdigest()
        event['received'] = receipt.isoformat()
    with capture_transaction(db, journal):
        if db.execute('SELECT 1 FROM interruptions').fetchone():
            raise ValueError('Trial interrupted. Start a new trial')
        events = read_events(db)
        if events and stamp <= pd.Timestamp(events[-1]['stamp']):
            raise ValueError('Out-of-order event')
        day, bar_number = divmod(len(events), 72)
        if day >= len(header['dates']) or stamp != (
                pd.Timestamp(header['dates'][day]+' 09:15', tz=ZONE) + bar_number*STEP):
            raise ValueError('Missing forward observation. Start a fresh trial')
        suspended = bool(events and events[-1]['suspended'])
        if suspended and not events[-1].get('exposed'):
            raise ValueError('Trial suspended. Review the observations')
        engine = engine or BacktestEngine(settings)
        if engine.settings != settings or engine.fees not in (Fees(), Fees.forward()):
            raise ValueError('Trial engine differs from frozen settings')
        engine.fees = Fees.forward()
        engine.set_strategy_mode(limits['mode'])
        start = perf_counter()
        result = engine.resume(frame(events+[event]), db, sessions=set(header['dates']),
                               as_of=stamp+STEP, delay_bars=limits['delay_bars'],
                               halt=halt or suspended or spread > limits['max_spread_bp'])
        event['exposed'] = bool(result.exposure or result.pending)
        event['latency_ms'] = (perf_counter()-start)*1000
        event['completed'] = now().isoformat()
        age_at_decision = (pd.Timestamp(event['completed'])-stamp-STEP).total_seconds()
        event['suspended'] = bool(halt or suspended or spread > limits['max_spread_bp'] or
            not age <= age_at_decision <= limits['max_age_seconds'] or
            event['latency_ms'] > limits['max_latency_ms'] or result.risk['locked']
            or any(d['action']=='ALERT' for d in result.decisions))
        event['digest'] = sha256(encode(snapshot(result)).encode()).hexdigest()
        db.execute('INSERT INTO arrivals VALUES (?,?)', (event['stamp'], encode(event)))
    return event


def review(db, settings, journal):
    header = header_for(db, settings)
    events = read_events(db)
    report = dict(paper_only=True, live_authorized=False, status='OBSERVATION_ONLY',
                  complete_sessions=0, blockers=[], daily=[], weekly={})
    issues = report['blockers']
    issues.extend(row[0] for row in db.execute('SELECT reason FROM interruptions'))
    if any('quote_time' not in event for event in events):
        issues.append('Unverified quote timestamp')
    if not events:
        issues.append('No forward observations')
        return report
    engine = BacktestEngine(settings)
    engine.fees = Fees.forward()
    engine.set_strategy_mode(header['policy']['mode'])
    if not Path(journal).is_file():
        raise ValueError('Missing paper journal')
    # Audit a consistent snapshot without changing the original paper ledger.
    with tempfile.TemporaryDirectory() as temp:
        copy = Path(temp)/'audit.sqlite'
        source = sqlite3.connect(Path(journal).resolve().as_uri()+'?mode=ro', uri=True)
        target = sqlite3.connect(copy)
        try:
            source.backup(target)
            count = sum('bar' in json.loads(row[0]) for row in
                        target.execute('SELECT payload FROM events WHERE id>0'))
            if count != len(events):
                raise ValueError('Observation and journal counts differ')
        finally:
            target.close()
            source.close()
        saved = run(engine, events, header['dates'], copy)
    last = events[-1]
    from app.paper_learning import diagnose, forecast_errors, trade_feedback
    report['execution'] = diagnose(saved.trades)
    report['forecast_quality'] = forecast_errors(saved.forecasts, frame(events))
    if last['digest'] != sha256(encode(snapshot(saved)).encode()).hexdigest():
        issues.append('Journal mismatch')
    data = frame(events)
    end = str(data.index[-1].date())
    if last['suspended'] or saved.risk['locked']:
        issues.append('Suspended')
    if saved.pending or saved.unresolved or saved.exposure:
        issues.append('Outstanding exposure or pending signal')
    if not saved.trades:
        issues.append('Zero feasible modeled trades')
    if any(d['action']=='ALERT' for d in saved.decisions):
        issues.append('Execution or model alerts')
    cash = settings.INITIAL_CAPITAL
    for day in header['dates']:
        if day > end:
            break
        positions = [e for e in events if e['stamp'][:10]==day]
        trades = [t for t in saved.trades if t.exit_timestamp[:10]==day]
        net = money(sum(t.pnl for t in trades))
        fees = money(sum(t.transaction_costs for t in trades))
        cash = money(cash+net)
        expected = pd.date_range(day+' 09:15', periods=72, freq=STEP, tz=ZONE)
        observed = data.index[data.index.strftime('%Y-%m-%d')==day]
        complete = observed.equals(expected)
        if complete:
            report['complete_sessions'] += 1
        else:
            issues.append('Incomplete session '+day)
        marks = [x for x in saved.equity_curve if x['timestamp'][:10]==day]
        if complete and (not marks or marks[-1]['equity']!=cash):
            issues.append('Cash mismatch '+day)
        decisions = [d for d in saved.decisions if d['timestamp'][:10]==day]
        daily = dict(date=day, bars=len(positions), missing=72-len(positions),
                     trades=len(trades), net=net, fees=fees, cash=cash,
                     slippage=money(sum(t.slippage for t in trades)),
                     actions=dict(Counter(d['action'] for d in decisions)),
                     skips=dict(Counter(d['reason'] for d in decisions if d['action']=='SKIP')),
                     max_latency_ms=max((e['latency_ms'] for e in positions),default=None),
                     max_spread_bp=max((e['spread_bp'] for e in positions),default=None))
        report['daily'].append(daily)
        week = pd.Timestamp(day).strftime('%G-W%V')
        totals = report['weekly'].setdefault(week, Counter())
        totals.update({k:daily[k] for k in ('trades','net','fees','slippage','missing')})
        totals['alerts'] += daily['actions'].get('ALERT',0)
    if report['complete_sessions'] == len(report['daily']) and not issues:
        report['trade_feedback'] = trade_feedback(saved.trades, [day['date'] for day in report['daily']])
    if report['complete_sessions'] < header['policy']['min_sessions']:
        issues.append('Fewer than 60 complete forward sessions')
    if not saved.pending and not saved.exposure and report['daily'][-1]['missing']==0:
        # Match forward boundaries. A terminal backtest suppresses the last decision.
        replay = run(engine, events, header['dates'], ':memory:')
        if encode(snapshot(saved)) != encode(snapshot(replay)):
            issues.append('Independent replay divergence')
            report.pop('trade_feedback', None)
        stressed = BacktestEngine(settings)
        stressed.fees = Fees.forward()
        stressed.set_strategy_mode(header['policy']['mode'])
        stressed.configure_costs(slippage_percent=2*engine.fees.slippage_percent)
        risk = stressed.run(data, sessions=set(header['dates']), delay_bars=STRESS_DELAY,
                            as_of=data.index[-1]+STEP)
        report['stress_net'] = risk.metrics.net_pnl
        report['stress_drawdown_pct'] = risk.metrics.max_drawdown_pct
        if (risk.metrics.net_pnl <= 0 or risk.metrics.max_drawdown_pct >= 3
                or risk.unresolved or risk.pending or risk.risk['locked']
                or any(d['action']=='ALERT' for d in risk.decisions)):
            issues.append('Stress review failed')
    else:
        issues.append('Daily reconciliation pending')
    report['mean_daily_ci95'] = interval([d['net'] for d in report['daily']])
    if not report['mean_daily_ci95'] or report['mean_daily_ci95'][0] <= 0:
        issues.append('Insufficient evidence for positive net value')
    report['max_drawdown_pct'] = saved.metrics.max_drawdown_pct
    if report['max_drawdown_pct'] >= header['policy']['max_drawdown_pct']:
        issues.append('Drawdown limit')
    if not issues:
        report['status'] = 'PAPER_REVIEW_ONLY'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['init','capture','review'])
    parser.add_argument('directory', type=Path)
    parser.add_argument('--calendar', type=Path)
    parser.add_argument('--mode', choices=BacktestEngine.ALL_MODES, default='CASH')
    args = parser.parse_args()
    settings = Settings(_env_file=None, ENVIRONMENT='paper', PAPER_TRADING=True)
    folder = args.directory
    if args.action=='init':
        if not args.calendar:
            parser.error('Provide ordinary session dates with --calendar')
        folder.mkdir(parents=True, exist_ok=False)
    elif not (folder/'trial.sqlite').is_file():
        parser.error('Unknown trial')
    db = sqlite3.connect(folder/'trial.sqlite')
    try:
        journal = folder/'paper.sqlite'
        if args.action=='init':
            initialize(db, settings, args.mode, args.calendar.read_text().splitlines())
        elif args.action=='capture':
            import sys
            engine = BacktestEngine(settings)
            mode = header_for(db, settings)['policy']['mode']
            for key, adapter in [('CHRONOS', engine.chronos), ('TIMESFM', engine.timesfm)]:
                if key in mode and not adapter.load_model():
                    raise RuntimeError('Unavailable frozen model '+key)
            for line in sys.stdin:
                event = capture(db, settings, journal, json.loads(line), engine=engine)
                print(encode(event), flush=True)
                if event['stamp'][11:16]=='15:10' or event['suspended']:
                    from app.paper_monitor import publish
                    publish(folder, settings)
        else:
            print(encode(review(db, settings, journal)))
    finally:
        db.close()


if __name__=='__main__':
    main()

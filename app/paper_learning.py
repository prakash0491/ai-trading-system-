"""Walk-forward diagnostics and adaptive shadow books for five-minute paper trials."""
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256

import numpy as np
import pandas as pd

from app.backtesting.research import interval
from app.data.indicators import TechnicalIndicators
from app.economics import Fees, money
from app.forward_rules import ENTRY_DELAY, STRESS_DELAY
from app.risk.risk_engine import RiskEngine
from app.strategy.signal_engine import SignalResult
from app.trading.journal import encode
from app.trading.paper_trader import PaperTrader

MIN_HISTORY = 20
LOOKBACK = 60
FEATURES = ('momentum', 'ema_gap', 'vwap_gap', 'range', 'rsi', 'volume', 'session')
STEP = pd.Timedelta(minutes=5)


class LearningUnavailable(ValueError):
    """A complete observation stream may still lack usable learning examples."""


def features(data):
    bars = TechnicalIndicators().calculate_all(data)
    return pd.DataFrame({
        'momentum': bars.close.pct_change(3),
        'ema_gap': (bars.ema_20 - bars.ema_50) / bars.close,
        'vwap_gap': bars.close / bars.vwap - 1,
        'range': bars.atr / bars.close,
        'rsi': bars.rsi / 100,
        'volume': np.log1p(bars.volume_ratio),
        'session': (bars.index.hour * 60 + bars.index.minute - 555) / 360,
    }, index=data.index).replace([np.inf, -np.inf], np.nan), bars


def fit(history, target):
    """Ridge with a fixed penalty. Each target uses its own eligible training rows."""
    rows = [r for day in history for r in day if r[target] is not None]
    if len({r['cutoff'][:10] for r in rows}) < MIN_HISTORY:
        return None
    x = np.asarray([r['features'] for r in rows])
    y = np.asarray([r[target] for r in rows])
    center = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=1e-8)
    normalized = (x-center)/scale
    weights = np.linalg.solve(normalized.T @ normalized + 50*np.eye(len(FEATURES)),
                              normalized.T @ (y-y.mean()))
    coef = weights/scale
    return dict(n=len(rows), intercept=float(y.mean()-center @ coef),
                weights=dict(zip(FEATURES, coef.tolist(), strict=True)))


def predict(model, values):
    if model is None:
        return None
    return model['intercept'] + sum(model['weights'][k]*v
                                    for k, v in zip(FEATURES, values, strict=True))


def new_book(settings, stress=False):
    fees = Fees.forward()
    if stress:
        fees = replace(fees, slippage_percent=2*fees.slippage_percent)
    book = PaperTrader(RiskEngine(settings), fees)
    book.delay_bars = STRESS_DELAY if stress else ENTRY_DELAY
    return book


def isolated_outcome(settings, rows, i, signal):
    """Label an independent opportunity. Never add overlapping outcomes to equity."""
    book = new_book(settings)
    book.on_bar(rows[i].Index, rows[i])
    book.queue(signal)
    for bar in rows[i+1:i+1+book.delay_bars+settings.MAX_HOLDING_CANDLES]:
        book.on_bar(bar.Index, bar)
        if book.trades:
            return book.trades[0].pnl
        if not book.position and not book.pending:
            break
    return None


def diagnose(trades, fees=Fees()):
    groups = Counter()
    by_exit = Counter()
    for t in trades:
        by_exit[t.exit_reason] += t.pnl
        if t.pnl < 0:
            if t.gross_pnl + t.slippage >= 0:
                groups['costs_reversed_gain'] += 1
            else:
                groups['adverse_price'] += 1
            if t.exit_reason == 'STOP_LOSS' and t.exit_price < fees.fill(t.stop_loss, 'SELL'):
                groups['gap_through_stop'] += 1
    return dict(trades=len(trades), wins=sum(t.pnl > 0 for t in trades),
                net=money(sum(t.pnl for t in trades)),
                fees=money(sum(t.transaction_costs for t in trades)),
                slippage=money(sum(t.slippage for t in trades)),
                pnl_by_exit={key:money(value) for key,value in by_exit.items()},
                loss_counts=dict(groups))


def trade_feedback(trades, dates):
    """Score a loss filter on the original fills before incorporating each day's P&L."""
    by_day = {day: [] for day in dates}
    for trade in trades:
        by_day[trade.exit_timestamp[:10]].append(trade)
    histories = {key: [] for key in ('opening', 'midday', 'afternoon')}
    observations = []
    evidence = {}

    def estimate(values):
        window = values[-LOOKBACK:]
        active = sum(item['count']>0 for item in window)
        count = sum(item['count'] for item in window)
        pnl = [money(item['net']) for item in window]
        bounds = interval(pnl) if active >= 5 and count >= 10 else None
        return dict(active_days=active, trades=count, net=money(sum(pnl)), ci95=bounds,
                    flag=bool(bounds and bounds[1]<0))

    for day, closed in by_day.items():
        totals = {key:dict(count=0, net=0.) for key in histories}
        for trade in closed:
            clock = trade.entry_timestamp[11:16]
            bucket = 'opening' if clock<'11:00' else 'midday' if clock<'12:30' else 'afternoon'
            previous = evidence.get(bucket, {})
            observations.append(dict(day=day, entry=trade.entry_timestamp, period=bucket,
                flagged_before_entry=previous.get('flag',False), net=trade.pnl,
                exit_reason=trade.exit_reason, fees=trade.transaction_costs,
                slippage=trade.slippage))
            totals[bucket]['net'] += trade.pnl
            totals[bucket]['count'] += 1
        for key, values in histories.items():
            values.append(totals[key])
            evidence[key] = estimate(values)
    flagged = [r for r in observations if r['flagged_before_entry']]
    return dict(periods=evidence, decisions=observations,
                flagged_losses=sum(r['net']<0 for r in flagged),
                flagged_winners=sum(r['net']>0 for r in flagged),
                flagged_net=money(sum(r['net'] for r in flagged)))


def forecast_errors(forecasts, data):
    """Score only completed same-session outcomes, with drift against the prior 20 days."""
    by_model = {}
    for record in forecasts:
        start = pd.Timestamp(record['cutoff'])
        end = start + (record['horizon']-1)*STEP
        if end.date() != start.date() or end not in data.index:
            continue
        actual = float(data.at[end, 'close'])
        by_model.setdefault(record['model'], []).append(dict(
            date=str(end.date()), error=abs(actual-record['q50']),
            benchmark=abs(actual-record['last']), bias=record['q50']-actual,
            covered=record['q10'] <= actual <= record['q90']))
    result = {}
    for key, records in by_model.items():
        values = pd.DataFrame(records)
        daily = values.groupby('date').mean()
        prior = daily.iloc[-25:-5].error.mean() if len(daily)>=25 else None
        recent = daily.tail(5).error.mean()
        # Estimate systematic error using completed prior sessions only.
        correction = daily.bias.shift(1).rolling(20, min_periods=10).mean()
        offsets = values.date.map(correction)
        valid = offsets.notna()
        result[key] = dict(n=len(records), mae=values.error.mean(),
                           corrected_n=int(valid.sum()),
                           raw_matched_mae=values.error[valid].mean() if valid.any() else None,
                           corrected_mae=(values.bias-offsets).abs().mean() if valid.any() else None,
                           next_bias_adjustment=-daily.tail(20).bias.mean() if len(daily)>=10 else None,
                           last_price_mae=values.benchmark.mean(), bias=values.bias.mean(),
                           coverage=values.covered.mean(), recent_mae=recent, prior_mae=prior,
                           drift=bool(prior is not None and recent > 1.25*prior))
    return result


def session_examples(settings, rows, inputs, model, books):
    examples = []
    for i, bar in enumerate(rows):
        for book in books.values():
            book.on_bar(bar.Index, bar)
        cutoff = bar.Index+STEP
        if (i+12+ENTRY_DELAY >= len(rows)
                or (cutoff+(12+ENTRY_DELAY)*STEP).strftime('%H:%M') > settings.FORCE_EXIT_TIME
                or bar.volume <= 0 or not np.isfinite(inputs[i]).all()):
            continue
        x = inputs[i].tolist()
        ema = bar.ema_crossover > 0
        signal = SignalResult('LONG', 'shadow opportunity', 0., {},
                              dict(atr=bar.atr, volume=bar.volume), None, None, None)
        expected = predict(model.get('net'), x)
        prediction = predict(model.get('return_bp'), x)
        accept = expected is not None and expected > 0
        for name, book in books.items():
            if name.startswith('ema') and not ema:
                continue
            if name.startswith('learned') and not accept:
                continue
            if (cutoff+(12+book.delay_bars)*STEP).strftime('%H:%M') > settings.FORCE_EXIT_TIME:
                continue
            if not book.position and not book.pending:
                book.queue(signal)
        # Future bars are used only as labels. fit() sees this list on later days.
        examples.append(dict(cutoff=cutoff.isoformat(), features=x, ema=bool(ema),
            forecast_bp=prediction, predicted_net=expected, accepted=accept,
            return_bp=10000*(rows[i+12].close/bar.close-1),
            net=isolated_outcome(settings, rows, i, signal)))
    return examples


def train(history):
    sample = history[-LOOKBACK:]
    model = {key:fit(sample,key) for key in ('net','return_bp')}
    model['through'] = sample[-1][-1]['cutoff'][:10]
    model['training_sha256'] = sha256(encode(sample).encode()).hexdigest()
    model['version'] = sha256(encode(model).encode()).hexdigest()[:16]
    return model


def analyze(data, settings, freeze_after=None):
    if not settings.PAPER_TRADING or settings.TIMEFRAME!='FIVE_MINUTE' or (
            settings.FORECAST_HORIZON, settings.MAX_HOLDING_CANDLES) != (12,12):
        raise ValueError('Learning requires five-minute paper bars and a 12-bar horizon')
    if data.index.tz is None or not data.index.is_monotonic_increasing or data.index.has_duplicates:
        raise ValueError('Ordered unique timezone-aware candles required')
    data = data.tz_convert('Asia/Kolkata')
    if (data.empty or not np.isfinite(data[['open','high','low','close','volume']]).all().all()
            or (data.volume <= 0).any()):
        raise ValueError('Learning requires valid executable bars')
    if freeze_after and len(data)<MIN_HISTORY*72:
        raise ValueError('Insufficient history for a frozen checkpoint')
    x, indicators = features(data)
    history, versions, results = [], [], []
    books = {}
    model = {}
    errors = []
    diagnostics = Counter()
    for date, day in indicators.groupby(indicators.index.normalize()):
        expected = pd.date_range(date+pd.Timedelta(hours=9, minutes=15), periods=72, freq=STEP)
        if not day.index.equals(expected):
            raise ValueError('Incomplete session '+str(date.date()))
        if len(history) >= MIN_HISTORY and not books:
            books = {name:new_book(settings,name.endswith('stress'))
                     for name in ('ema','ema_stress','learned','learned_stress')}
        before = {k:b.risk_engine.capital for k,b in books.items()}
        examples = session_examples(settings, list(day.itertuples()), x.loc[day.index].to_numpy(),
                                    model, books)
        if not examples or any(b.position or b.pending for b in books.values()):
            raise LearningUnavailable('No usable observations or unresolved shadow position')
        if books:
            outcome = {k:money(b.risk_engine.capital-before[k]) for k,b in books.items()}
            results.append(dict(date=str(date.date()), version=model['version'],
                                trained_through=model['through'], **outcome))
            for row in examples:
                if row['forecast_bp'] is not None:
                    errors.append((abs(row['forecast_bp']-row['return_bp']),abs(row['return_bp'])))
                if row['net'] is None:
                    diagnostics['infeasible'] += 1
                elif row['predicted_net'] is not None:
                    if row['accepted']:
                        diagnostics['accepted_loss' if row['net']<0 else 'accepted_nonloss'] += 1
                    else:
                        diagnostics['missed_gain' if row['net']>0 else 'avoided_nonprofit'] += 1
        history.append(examples)
        if len(history)>=MIN_HISTORY and (freeze_after is None or str(date.date())<=freeze_after):
            model = train(history)
            versions.append(model)
    if freeze_after and (not versions or versions[-1]['through']!=freeze_after):
        raise ValueError('Choose an existing checkpoint date after training')
    summary = {}
    for name, book in books.items():
        metrics = diagnose(book.trades, book.fees)
        metrics['max_dd_pct'] = max(e['drawdown_pct'] for e in book.equity_curve)
        metrics['locked'] = book.risk_engine.locked
        metrics['ledger'] = [asdict(t) for t in book.trades]
        metrics['skips'] = dict(Counter(d['reason'] for d in book.decisions if d['action']=='SKIP'))
        if money(sum(day[name] for day in results)) != metrics['net']:
            raise ArithmeticError('Shadow cash and trade ledger disagree')
        metrics['daily_ci95'] = interval([d[name] for d in results])
        summary[name] = metrics
    paired = interval([d['learned']-d['ema'] for d in results]) if results else None
    reasons = []
    if len(results)<60:
        reasons.append('Collect 60 evaluation sessions after initial training')
    if not model.get('net'):
        reasons.append('Insufficient sessions with feasible paper entries')
    for name in ('learned','learned_stress'):
        if name not in summary:
            continue
        stats = summary[name]
        if stats['trades']<30 or not stats['daily_ci95'] or stats['daily_ci95'][0]<=0:
            reasons.append(name+' lacks positive after-cost evidence or sufficient trades')
        if stats['locked'] or stats['max_dd_pct']>=3:
            reasons.append(name+' breached the drawdown rule')
    if not paired or paired[0]<=0:
        reasons.append('No clear improvement over EMA')
    suggestions = []
    if diagnostics['infeasible']:
        suggestions.append('Check whole-share sizing and fees on rejected entries before changing signals.')
    if diagnostics['missed_gain'] > diagnostics['accepted_loss']:
        suggestions.append('Review profitable skips by time of day and forecast error before changing the filter.')
    if errors and np.mean(errors, axis=0)[0] >= np.mean(errors, axis=0)[1]:
        suggestions.append('The learned return missed the last-price benchmark. Review recent forecast bias.')
    if books and summary['learned']['loss_counts'].get('costs_reversed_gain'):
        suggestions.append('Inspect losing fills where fees and slippage erased the price gain.')
    return dict(sessions=len(history), evaluation_days=len(results), daily=results,
                suggestions=suggestions, frozen_after=freeze_after,
                versions=versions, books=summary, paired_ci95=paired, blockers=reasons,
                opportunities=dict(diagnostics), errors_bp=np.mean(errors,axis=0).tolist() if errors else None,
                status='SHADOW_ONLY' if reasons else 'PAPER_REVIEW_ONLY',
                examples=[row for session in history for row in session])

"""Local HTML report. All variable labels and values are escaped."""
from html import escape


def table(columns, rows):
    def cell(value):
        if value is None:
            return '—'
        if isinstance(value, float):
            return f'{value:,.2f}'
        return escape(str(value))

    headers = ''.join(f'<th>{cell(k)}</th>' for k in columns)
    body = ''.join('<tr>'+''.join(f'<td>{cell(x)}</td>' for x in row)+'</tr>' for row in rows)
    return f'<div><table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table></div>'


def render(report, filename):
    name = escape(report['symbol'])
    mode = escape(report['mode'])
    as_of = escape(report.get('as_of','Awaiting the first bar'))
    page = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>{name} | Paper trading review</title>
    <style>
    body{{margin:auto;max-width:1080px;background:#f2f6f7;color:#16324a;font:16px/1.5 system-ui;padding:23px}}
    header,section{{background:white;padding:22px;border-radius:12px;margin-bottom:16px}}
    header{{background:#143348;color:#fff}}h1,h2,p{{margin:0 0 10px}}h2{{font-size:21px}}
    div{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;margin:10px 0}}
    td,th{{text-align:right;border-bottom:1px solid #dce6e9;padding:9px;white-space:nowrap}}
    td:first-child,th:first-child{{text-align:left}}th{{background:#eaf3f6}}
    a{{color:#116579}}summary{{cursor:pointer;font-weight:600}}small{{color:#b3e5df}}
    li{{margin:4px}}.flag{{border-left:4px solid #c37a29;padding-left:12px}}
    </style><header><small>PAPER ONLY · {as_of}</small><h1>{name} · {mode}</h1>
    {report['complete_sessions']} complete forward sessions · {escape(report['status'])}</header>"""]
    add = page.append
    if report.get('development'):
        add('<section><h2>Historical development check</h2><p>RELIANCE, 7 November 2025 to 13 May 2026. Each shadow account starts with ₹100,000 and caps of ₹250 per trade and ₹500 daily. The first 20 sessions train the learner. The remaining days evaluate it.</p></section>')
    if report['blockers']:
        add('<section><h2>Review required</h2><ul class="flag">')
        add(''.join(f'<li>{escape(s)}</li>' for s in report['blockers']))
        add('</ul></section>')
    actual = report.get('execution')
    if actual:
        add('<section><h2>Recorded paper decisions</h2>')
        add(table(['Trades','Wins','Net ₹','Fees ₹','Slippage ₹','Stress ₹','Max DD %'],
                  [[actual['trades'],actual['wins'],actual['net'],actual['fees'],actual['slippage'],
                    report.get('stress_net'),report['max_drawdown_pct']]]))
        counts = actual['loss_counts']
        add(f"""<p>Adverse price moves accounted for {counts.get('adverse_price',0)} losses.
            Costs erased a flat or positive move on {counts.get('costs_reversed_gain',0)} trades.
            Stops gapped through on {counts.get('gap_through_stop',0)} trades.</p>""")
        add('</section>')
    if report.get('trade_feedback'):
        feedback = report['trade_feedback']
        add('<section><h2>Repeated losses by entry time</h2>')
        add(table(['Entry period','Trading days','Trades','Net ₹','Next review'],
                  [[name, values['active_days'], values['trades'], values['net'],
                    'Flag losses' if values['flag'] else 'Insufficient sample' if values['ci95'] is None
                    else 'No flag'] for name,values in feedback['periods'].items()]))
        add(f"""<p>Using only earlier sessions, the filter flagged {feedback['flagged_losses']}
            losing and {feedback['flagged_winners']} winning trades. Those original trades
            earned ₹{feedback['flagged_net']:,.2f} net. The filter is advisory.</p></section>""")
    if report.get('forecast_quality'):
        add('<section><h2>Forecast feedback</h2>')
        add(table(['Model','Scored','MAE ₹','Last ₹','Matched','Raw ₹','Bias-corrected ₹','Drift'],
                  [[name, m['n'], m['mae'], m['last_price_mae'], m['corrected_n'],
                    m['raw_matched_mae'], m['corrected_mae'],
                    ('Pending' if m['prior_mae'] is None else 'Review' if m['drift'] else 'Within limit')]
                   for name,m in report['forecast_quality'].items()]))
        add('<p>Matched forecasts compare the same outcomes before and after correcting the average signed error from earlier sessions.</p></section>')
    if report.get('learning_paused'):
        add('<section><h2>Learning paused</h2>'+escape(report['learning_paused'])+'</section>')
    learning = report.get('learning')
    if learning:
        add(f"""<section><h2>Learning from completed sessions</h2>
        <p>{learning['evaluation_days']} later evaluation sessions · {learning['status']}</p>""")
        if learning['versions']:
            version = learning['versions'][-1]
            add(f"<p>Checkpoint {version['version']} trained through {version['through']}.</p>")
        else:
            add(f"<p>{20-learning['sessions']} more complete sessions needed for the first fit.</p>")
        if learning['books']:
            add(table(['Shadow strategy','Trades','Net ₹','Fees ₹','Max DD %','Daily 95% interval ₹'],
                      [[key.replace('_',' ').upper(), m['trades'], m['net'], m['fees'], m['max_dd_pct'],
                        ' to '.join(f'{v:.2f}' for v in m['daily_ci95']) if m['daily_ci95'] else None]
                       for key,m in learning['books'].items()]))
            diagnostics = learning['opportunities']
            add(table(['Isolated simulated opportunities','Count'],
                      [[k.replace('_',' '),v] for k,v in diagnostics.items()]))
            add('<p>These one-at-a-time opportunities overlap. Only the shadow accounts enforce portfolio limits across entries. Stress doubles slippage and delays entry one bar.</p>')
            if learning['errors_bp']:
                learned, last = learning['errors_bp']
                add(f'<p>One-hour mean absolute error was {learned:.2f} basis points for the learned return and {last:.2f} for the unchanged-price forecast.</p>')
        for reason in learning['blockers']:
            add('<p class="flag">'+escape(reason)+'</p>')
        if learning['suggestions']:
            add('<h2>What to investigate</h2>')
            for note in learning['suggestions']:
                add('<p>'+escape(note)+'</p>')
        if learning['daily']:
            add('<details><summary>Daily shadow results and training dates</summary>')
            add(table(['Date','Trained through','EMA ₹','Learned ₹','EMA stress ₹','Learned stress ₹'],
                      [[row[k] for k in ('date','trained_through','ema','learned','ema_stress','learned_stress')]
                       for row in reversed(learning['daily'])]))
            add('</details>')
        add('</section>')
    if report['weekly']:
        add('<section><h2>Weekly monitoring</h2>')
        add(table(['Week','Trades','Net ₹','Fees ₹','Slip ₹','Spread bp','Change bp','Max ms','Alerts'],
                  [[week]+[m.get(k) for k in ('trades','net','fees','slippage','spread_mean_bp',
                                              'spread_change_bp','latency_max_ms','alerts')]
                   for week,m in reversed(list(report['weekly'].items()))]))
        add('<details><summary>Daily reconciliation</summary>')
        add(table(['Date','Bars','Missing','Trades','Net ₹','Cash ₹','Skips'],
                  [[d[k] for k in ('date','bars','missing','trades','net','cash')]+
                   [', '.join(f'{k} ({v})' for k,v in d['skips'].items())] for d in reversed(report['daily'])]))
        add('</details></section>')
    add(f'<a href="{escape(filename)}">Detailed results and checkpoints (JSON)</a></html>')
    return ''.join(page)

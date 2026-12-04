"""Conservative score-anomaly audit; proposals require human confirmation.
Uses stable normalized score states, not raw video. No model inference.
"""
from bisect import bisect_right
import re
import pandas as pd

COLUMNS = ['innings','timestamp','score_before','score_after','prior_wicket_timestamp',
           'not_out_support','progression_states','progression_span','return_before_progression','status']


def audit_score_anomalies(stable_scores, records, boundaries=(), *, lookahead=45.,
                          decision_before=15., decision_after=10., max_event_age=90.):
    boundaries = sorted(boundaries)
    states = sorted(stable_scores, key=lambda s: s['timestamp'])
    # Exact standalone decision phrases only; avoid LAST WICKET, NOT OUT? etc.
    decisions = []
    for record in records:
        t = float(record['timestamp'])
        for text in record.get('ocr_text') or []:
            phrase = re.sub(r'\s+', ' ', str(text).strip().upper())
            if phrase in {'NOT OUT', 'DECISION NOT OUT', 'FINAL DECISION NOT OUT',
                          'DECISION: NOT OUT', 'FINAL DECISION: NOT OUT'}:
                decisions.append(t)
                break
    rows = []
    proposed_keys = set()
    previous = None
    innings = None
    last_increment = None
    for i, state in enumerate(states):
        t = float(state['timestamp'])
        r, w = int(state['runs']), int(state['wickets'])
        inn = 1 + bisect_right(boundaries, t)
        if inn != innings:
            innings, previous, last_increment = inn, state, None
            continue
        pr, pw = int(previous['runs']), int(previous['wickets'])
        if r >= pr and w >= pw:
            if w > pw:
                last_increment = (t, w) if w == pw+1 else None
            previous = state
            continue
        prior = (last_increment[0] if last_increment and last_increment[1] == pw else None)
        not_out = len(set(x for x in decisions if t-decision_before <= x <= t+decision_after
                          and 1+bisect_right(boundaries,x) == inn
                          and (prior is None or x >= prior)))
        distinct = {(r,w)}
        last_runs, last_time = r, t
        returned = False
        for s in states[i+1:]:
            u = float(s['timestamp'])
            if u > t+lookahead or 1+bisect_right(boundaries,u) != inn:
                break
            rr, ww = int(s['runs']), int(s['wickets'])
            if ww >= pw and rr >= pr:
                if len(distinct) < 2:
                    returned = True
                break
            if ww == w and rr > last_runs:
                distinct.add((rr,ww))
                last_runs, last_time = rr, u
        span = last_time-t
        if r < pr:
            status = 'Runs regression - possible replay/OCR/reset'
        elif w != pw-1:
            status = 'Multiple wicket decrease - review'
        elif returned:
            status = 'Temporary decrease - replay or correction review'
        elif (prior is not None and t-prior <= max_event_age and not_out >= 2
              and len(distinct) >= 2 and span >= 3):
            key = (inn, prior)
            if key in proposed_keys:
                status = 'Follow-up lower-wicket state - review'
            else:
                status = 'Supported reversal candidate - verify'
                proposed_keys.add(key)
        else:
            status = 'Wicket decrease - review required'
        rows.append(dict(innings=inn,timestamp=t,score_before=f'{pr}-{pw}',score_after=f'{r}-{w}',
                         prior_wicket_timestamp=prior,not_out_support=not_out,
                         progression_states=len(distinct),progression_span=round(span,3),
                         return_before_progression=returned,status=status))
        # Do not change the trusted baseline or cancel an event from an unverified anomaly.
    df = pd.DataFrame(rows, columns=COLUMNS)
    proposed = df.loc[df.status == 'Supported reversal candidate - verify','timestamp'].tolist()
    return {'anomalies_df':df,'proposed_reversals':proposed}

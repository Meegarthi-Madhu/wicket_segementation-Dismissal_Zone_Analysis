"""Conservative innings-reset candidates from cached OCR; no video/model inference.

Development heuristics for conventional cricket broadcasts. A supported reset is
not a verified innings transition; review before using it as a tracker boundary.
"""
from collections import Counter
import re
import pandas as pd
from scoreboard_pipeline import (
    format_aware_selection, prepare_temporal_observations, stabilize_scores,
    extract_match_label, extract_target_runs,
)

COLUMNS = ['timestamp','previous_timestamp','score_before','score_after',
           'run_drop','wicket_drop','progression_states','progression_span',
           'old_score_return','target_support','terminal_support',
           'label_before','label_after','label_swap','status']


def _target_v1(texts):
    value = extract_target_runs(texts)
    if value is not None:
        return value
    for text in texts:
        m = re.search(r'\bTARGET\s*[:=-]?\s*(\d{1,3})\b', str(text).upper())
        if m:
            return int(m.group(1))
    return None



def _target(texts):

    # Preserve existing V1 recognition
    explicit = _target_v1(texts)

    if explicit is not None:
        return explicit

    tokens = [
        str(x).strip().upper()
        for x in texts
    ]

    # Require an explicit TARGET marker
    if "TARGET" not in tokens:
        return None

    # Consider standalone canonical 2-3 digit numbers
    values = {
        int(x)
        for x in tokens
        if re.fullmatch(r"[1-9]\d{1,2}", x)
    }

    # Reject ambiguous numerical evidence
    if len(values) != 1:
        return None

    return next(iter(values))


def _dominant_label(rows):
    counts = Counter(r['label'] for r in rows if r['label'])
    if not counts:
        return None
    label, count = counts.most_common(1)[0]
    return label if count >= 2 and count / sum(counts.values()) >= .7 else None


def propose_from_states(stable_scores, records, *, lookahead=60.,
                        evidence_window=45., min_run_drop=25,
                        max_reset_runs=40, max_reset_wickets=2):
    """Return candidate table; use only supported candidates for later review."""
    states = sorted(stable_scores, key=lambda s: s['timestamp'])
    evidence = []
    for r in sorted(records, key=lambda r: r['timestamp']):
        texts = r.get('ocr_text') or []
        evidence.append({'timestamp': float(r['timestamp']),
                         'label': extract_match_label(texts),
                         'target': _target(texts),
                         'all_out': any(re.fullmatch(r'ALL\s*OUT', str(x).strip().upper()) for x in texts)})
    rows = []
    previous = None
    last_review = None
    for i, state in enumerate(states):
        t, r, w = float(state['timestamp']), int(state['runs']), int(state['wickets'])
        if previous is None:
            previous = state
            continue
        p, pr, pw = float(previous['timestamp']), int(previous['runs']), int(previous['wickets'])
        reset = (pr-r >= min_run_drop and w <= pw and r <= max_reset_runs
                 and w <= max_reset_wickets and (pr >= 40 or pw >= 3))
        if not reset:
            if r >= pr and w >= pw:
                previous = state
                last_review = None
            continue
        # Avoid repeated reports of the same low-score episode after an abstention.
        if last_review is not None and t-last_review < lookahead:
            continue
        future = [s for s in states[i+1:] if s['timestamp'] <= t+lookahead]
        last = (r,w)
        distinct = {last}
        last_time = t
        old_return = False
        for s in future:
            rr, ww = int(s['runs']), int(s['wickets'])
            tt = float(s['timestamp'])
            if (rr,ww) == (pr,pw) and tt-t <= 25 and len(distinct) < 3:
                old_return = True
                break
            if rr >= last[0] and ww >= last[1] and ww-last[1] <= 2:
                if (rr,ww) != last:
                    distinct.add((rr,ww))
                    last = (rr,ww)
                    last_time = tt
        # Target evidence must match the last stable total + 1. Do not infer DLS targets.
        near = [x for x in evidence if max(p, t-evidence_window) <= x['timestamp'] <= t+5]
        target_support = sum(x['target'] == pr+1 for x in near)
        terminal_support = pw == 10 or sum(x['all_out'] for x in near if x['timestamp'] < t) >= 2
        before = _dominant_label([x for x in evidence if t-evidence_window <= x['timestamp'] < t])
        after = _dominant_label([x for x in evidence if t <= x['timestamp'] <= t+evidence_window])
        swap = bool(before and after and before.split(' v ')[::-1] == after.split(' v ') and before != after)
        persistent = len(distinct) >= 3 and last_time-t >= 5
        corroborated = target_support >= 2 or terminal_support or swap
        supported = persistent and corroborated and not old_return
        status = 'Supported candidate' if supported else ('Possible replay' if old_return else 'Review required')
        rows.append(dict(timestamp=t, previous_timestamp=p, score_before=f'{pr}-{pw}', score_after=f'{r}-{w}',
                         run_drop=pr-r,wicket_drop=pw-w,progression_states=len(distinct),
                         progression_span=round(last_time-t,3),old_score_return=old_return,
                         target_support=target_support,terminal_support=terminal_support,
                         label_before=before,label_after=after,label_swap=swap,status=status))
        if supported:
            previous = state
            last_review = None
        else:
            last_review = t
    return pd.DataFrame(rows, columns=COLUMNS)


def infer_innings_boundaries(records, score_format, **kwargs):
    if score_format not in ('R-W','W-R'):
        raise ValueError('Resolve score format before innings inference')
    corrected = [format_aware_selection(r, score_format) for r in records]
    observations = prepare_temporal_observations(corrected, score_format)
    stable = stabilize_scores(observations)
    candidates = propose_from_states(stable, corrected, **kwargs)
    supported = candidates[candidates.status == 'Supported candidate']
    return {'stable_scores': stable, 'candidates_df': candidates,
            'proposed_boundaries': supported.timestamp.tolist(),
            'status': 'Review required' if not candidates.empty and (candidates.status != 'Supported candidate').any()
                      else ('Supported candidates available' if not supported.empty else 'No supported transition observed')}

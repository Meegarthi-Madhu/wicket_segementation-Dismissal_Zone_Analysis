"""Read-only candidate-wise geometry audit. Requires automatic_pitch_geometry_pilot.py
in the same directory. No candidate selection, rank changes, physical verification,
or application publication. All original geometry and near-repeat checks are retained.
"""
import argparse
import csv
import json
import math
import re
from datetime import datetime
from pathlib import Path
import automatic_pitch_geometry_pilot as pilot


def safe_id(s):
    return isinstance(s, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,128}', s) is not None


def integer(v):
    return isinstance(v, int) and not isinstance(v, bool)


def audit(root, dataset, event_filter=None, *, output=None, progress=None):
    if not safe_id(dataset):
        raise ValueError('Invalid dataset ID')
    if event_filter is not None and not safe_id(event_filter):
        raise ValueError('Invalid event ID')
    dataset_root = root / 'data' / 'results' / dataset
    summary = json.loads((dataset_root / 'summary.json').read_text(encoding='utf-8-sig'))
    if summary.get('id') != dataset:
        raise ValueError('Dataset identity mismatch')
    events = summary['events']
    ids = [e.get('event') for e in events]
    if any(not safe_id(e) for e in ids) or len(ids) != len(set(ids)):
        raise ValueError('Invalid or duplicate event IDs')
    events = [e for e in events if event_filter is None or e['event'] == event_filter]
    if not events:
        raise ValueError('No matching events')
    output = Path(output) if output is not None else root / 'data' / 'auto_pitch_candidate_audit' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    pilot.cv2.setNumThreads(2)
    records = []
    event_rows = []
    for e in events:
        eid = e['event']
        candidates = e.get('bounce') or []
        print(f'Event: {eid} | {len(candidates)} original candidates', flush=True)
        event_row = {'event_id': eid, 'original_candidate_count': len(candidates), 'geometry_pass_count': 0, 'reason': ''}
        event_rows.append(event_row)
        if not candidates:
            event_row['reason'] = 'No ranked candidates'
            continue
        ranks = [b.get('rank') for b in candidates]
        frames = [b.get('candidate_frame') for b in candidates]
        if (not all(integer(r) and r > 0 for r in ranks) or sorted(ranks) != list(range(1, len(ranks)+1))
                or not all(integer(f) and f >= 0 for f in frames) or len(set(frames)) != len(frames)
                or candidates[ranks.index(1)]['candidate_frame'] != e.get('top_frame')):
            event_row['reason'] = 'Invalid original ranking or frame identity; no candidates evaluated'
            continue
        for b in sorted(candidates, key=lambda v: v['rank']):
            rank, frame = b['rank'], b['candidate_frame']
            print(f'  Candidate rank {rank} | source frame {frame}', flush=True)
            if progress: progress(f'Pitch geometry: {eid} · B{rank} · frame {frame}')
            sub = output / eid / f'rank_{rank}_frame_{frame}'
            sub.mkdir(parents=True, exist_ok=False)
            # A temporary view only: bypass event-level ambiguity gate for diagnostics.
            # Original candidate dictionary, rank and data on disk are never changed.
            view = dict(e, bounce=[dict(b)], top_frame=frame)
            try:
                if not all(math.isfinite(float(b[k])) for k in ('x','y')):
                    raise ValueError('Invalid candidate coordinates')
                result = pilot.calibrate_event(dataset_root, dataset, summary['video'], view, sub)
            except (OSError, KeyError, TypeError, ValueError, RuntimeError, pilot.cv2.error) as ex:
                result = {'event_id': eid, 'projection_accepted': False, 'reason': str(ex)}
            result.update(original_rank=rank, original_candidate_frame=frame,
                          original_candidate_count=len(candidates), original_top_frame=e.get('top_frame'),
                          candidate_selection='none', calibration_verified=False, ground_contact_verified=False)
            result['status'] = ('Geometry-only candidate hypothesis; not selected or verified' if result['projection_accepted']
                                else 'Withheld')
            result['image'] = str((sub / f'{eid}_calibration.jpg').relative_to(output)) if (sub / f'{eid}_calibration.jpg').is_file() else None
            records.append(result)
            event_row['geometry_pass_count'] += int(result['projection_accepted'])
            print('    GEOMETRY PASS (conditional only)' if result['projection_accepted'] else '    WITHHELD: '+result.get('reason','Unknown'), flush=True)
        event_row['reason'] = 'Geometry audit only; no bounce selected'
    report = dict(dataset=dataset, events_tested=len(events), candidate_hypotheses_tested=len(records),
                  geometry_pass_candidates=sum(r['projection_accepted'] for r in records),
                  events_with_geometry_pass=sum(e['geometry_pass_count']>0 for e in event_rows),
                  selected_bounces=0, verified_physical_positions=0, event_summary=event_rows, reports=records,
                  publication='Read-only diagnostic hypotheses; no application, heatmap, original ranking or dataset modifications.')
    (output / 'report.json').write_text(json.dumps(report, indent=2, default=pilot.json_default), encoding='utf-8')
    fields = ['event_id','original_rank','original_candidate_frame','original_candidate_count','projection_accepted','reason','conditional_lateral_m','conditional_distance_from_far_stumps_m','accepted_references','image','status']
    with (output/'candidate_geometry.csv').open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(records)
    print(f"Geometry passes: {report['geometry_pass_candidates']} / {len(records)} candidates", flush=True)
    print(f"Deliveries with at least one geometry pass: {report['events_with_geometry_pass']} / {len(events)}", flush=True)
    print('Selected bounces: 0 | Verified physical positions: 0', flush=True)
    print('Output:', output, flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--dataset',default='match03')
    p.add_argument('--event',default=None,help='Optional one-event audit')
    a=p.parse_args()
    audit(a.root,a.dataset,a.event)

if __name__ == '__main__':
    main()

"""Run per-delivery experimental TFIS V4, serially. Original results stay read-only."""
import argparse, json, re, sys, time
from pathlib import Path
from datetime import datetime
from tfis_auto_service import run_auto_tfis
from tfis_view import load_comparison


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True)
    p.add_argument('--event',action='append',help='Optional delivery ID; repeat for several deliveries. Default: all.')
    p.add_argument('--native',action='store_true',help='Optional fresh native ball inference for clips up to 180 frames; slower. Existing valid cached evidence is reused.')
    a=p.parse_args();root=Path(__file__).resolve().parents[1]
    if not re.fullmatch(r'[A-Za-z0-9_-]+',a.dataset):p.error('Invalid dataset ID')
    summary=json.loads((root/'data/results'/a.dataset/'summary.json').read_text(encoding='utf-8-sig'))
    if summary['id']!=a.dataset:p.error('Dataset identity mismatch')
    ids=[e['event'] for e in summary['events']]
    if len(set(ids))!=len(ids) or any(not re.fullmatch(r'[A-Za-z0-9_-]+',i) for i in ids):p.error('Invalid delivery IDs')
    chosen=list(dict.fromkeys(a.event)) if a.event else ids
    if any(i not in ids for i in chosen):p.error('Unknown delivery ID')
    reports=[];began=time.perf_counter()
    for i,ev in enumerate(chosen,1):
        start=time.perf_counter();print(f'[{i}/{len(chosen)}] {ev}',flush=True)
        row={'event':ev}
        try:
            outcome=run_auto_tfis(root,a.dataset,lambda s:print('  '+s,flush=True),event_id=ev,native_audit=a.native)
            row['outcome']=outcome
            if not outcome.startswith('skipped'):
                result=load_comparison(root,a.dataset,ev)
                if result['status']!='ready':raise ValueError('Saved evidence unavailable: '+str(result))
                row.update(status=result['decision']['status'],interval=[result['decision'].get('start'),result['decision'].get('end')],original_observations=len(result['points']),inferred_observations=sum(p['inside'] for p in result['points']),motion_hypotheses=len(result['hypotheses']))
            else:row['status']='skipped'
        except Exception as exc:
            row.update(status='error',error=str(exc))
        row['elapsed_s']=round(time.perf_counter()-start,2);reports.append(row);print(json.dumps(row),flush=True)
    counts={k:sum(r['status']==k for r in reports) for k in ('provisional_complete','partial','unresolved','skipped','error')}
    report={'dataset':a.dataset,'requested':len(chosen),'counts':counts,'elapsed_s':round(time.perf_counter()-began,2),'native_audit_requested':a.native,'verified_ground_contacts':0,'results':reports,'publication':'experimental comparison only; original trajectory and pitch results unchanged'}
    out=root/'data/tfis_match_batch'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');out.mkdir(parents=True,exist_ok=False)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2));print('Output:',out)

if __name__=='__main__':main()

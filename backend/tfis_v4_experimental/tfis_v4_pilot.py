"""TFIS V4 experimental evidence fusion, single quick delivery. No production writes.
Uses saved Camera V4 pose evidence, rechecks camera alignment and optional native tail audit.
Partial intervals and image-plane reversals are hypotheses, not physical contact labels.
Keep camera_v4_pilot.py, bounce_v2_pilot.py and tfis_v33_pilot.py alongside this file.
"""
import argparse, csv, json, math, re, tempfile, zipfile, hashlib
from datetime import datetime
from pathlib import Path
import camera_v4_pilot as camera
import bounce_v2_pilot as bounce


def load(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def csvread(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def flag(s): return str(s).lower()=='true'
def num(s):
    if s in ('',None):return None
    v=float(s)
    if not math.isfinite(v):raise ValueError('Invalid role evidence')
    return v


def partial_intervals(rows,fps):
    """Require local wrist separation followed by sustained approach in ONE block.
    Can stop at a closest observed region or at loss of evidence, not inferred contact.
    Thresholds are pilot heuristics, not learned or independently validated.
    """
    blocks={}
    for r in rows:
        if not r['near_repeat']:blocks.setdefault(r['block'],[]).append(r)
    possibilities=[]
    gap=max(2,round(.1*fps)); min_approach=.20
    for block,seq in blocks.items():
        for i in range(1,len(seq)-2):
            prev,cur,nxt=seq[i-1:i+2]
            if any(r['wrist'] is None for r in (prev,cur,nxt)):continue
            if not (prev['wrist']<=.20 and cur['wrist']>=.45 and nxt['wrist']>=.45):continue
            if cur['frame']-prev['frame']>gap or nxt['frame']-cur['frame']>gap:continue
            # Include only connected points with associated striker evidence.
            track=[]
            for r in seq[i:]:
                if r['distance'] is None or (track and r['frame']-track[-1]['frame']>gap):break
                track.append(r)
            if len(track)<5:continue
            # First minimum after a substantial approach from the maximum since wrist separation.
            peak=max(range(len(track)),key=lambda k:track[k]['distance'])
            if len(track)-peak<4:continue
            k=min(range(peak+1,len(track)),key=lambda j:track[j]['distance'])
            if k-peak<3:continue
            d0,d1=track[peak]['distance'],track[k]['distance']
            if d0-d1<min_approach or d1>.20:continue
            down=[b['distance']<=a['distance']+.025 for a,b in zip(track[peak:k],track[peak+1:k+1])]
            if sum(down)/len(down)<.8:continue
            # Do not extend across departure or beyond known near-striker observations.
            j=k
            while j+1<len(track) and track[j+1]['distance']<=min(.20,d1+.04):j+=1
            possibilities.append(dict(status='partial',start=cur['frame'],end=track[j]['frame'],block=block,
                release_bracket=[prev['frame'],cur['frame']],closest_frame=track[k]['frame'],
                closest_distance=d1,termination_status='near_striker_or_evidence_limit',
                reason='Wrist separation and sustained striker approach in one alignment block; termination unverified'))
    return possibilities


def validate_camera_evidence(pr, failures, repeat, start, rows, roles):
    full_repeats = sorted(start + k for k, v in repeat.items() if v)
    if sorted(failures) != sorted(pr['camera_failed_frames']):
        raise ValueError('Camera alignment failures changed; rerun Camera V4 phase report before fusion')
    if full_repeats != sorted(pr['near_repeat_frames']):
        raise ValueError('Full-span repeat evidence changed; rerun Camera V4 phase report before fusion')
    for r in rows:
        f = r['frame']
        saved = roles[f].get('near_repeat')
        if str(saved).lower() not in ('true', 'false') or flag(saved) != r['near_repeat'] or bool(repeat[f-start]) != r['near_repeat']:
            raise ValueError(f'Retained repeat evidence mismatch at source frame {f}')


def run(root,phase_path,tail_path,out):
    d=load(root/'summary.json');info=d['video'];fps=float(info['fps']);w,h=int(info['width']),int(info['height'])
    if len(d['events'])!=1 or not 0<fps<=120:raise ValueError('One quick delivery required')
    e=d['events'][0];ev=e['event'];start=round(float(e['start'])*fps);n=int(e['frames'])
    if not re.fullmatch(r'[A-Za-z0-9_-]+',ev) or not 1<=n<=480:raise ValueError('Invalid clip metadata')
    base=root/ev; raw=csvread(base/'points.csv');points={int(p['frame']):p for p in raw}
    if not points or len(points)!=len(raw):raise ValueError('Missing or duplicate saved observations')
    for f,p in points.items():
        if not(start<=f<start+n and 0<=float(p['x'])<w and 0<=float(p['y'])<h and 0<=float(p['confidence'])<=1):raise ValueError('Invalid observation')
    pr=load(phase_path)
    if pr.get('dataset')!=d['id'] or pr.get('event')!=ev:raise ValueError('Phase report identity mismatch')
    # Reuse existing strict coordinate checks, including the prior interval validity.
    prior,reason=bounce.phase_interval(phase_path,d['id'],ev,points)
    roles={int(p['frame']):p for p in csvread(phase_path.parent/'phase_observations.csv')}
    first,last=min(points)-start,max(points)-start
    _,align,repeat,methods=camera.decode(base/'original.mp4',first,last,info)
    failures=[k+start for k,m in align.items() if m is None]
    rows=bounce.stabilize(points,align,repeat,start,first,last)
    # Phase reports describe ALL decoded frames, including frames with no ball detection.
    # Compare full-span camera evidence, then check the subset of retained role rows.
    validate_camera_evidence(pr, failures, repeat, start, rows, roles)
    for r in rows:
        p=roles[r['frame']];r['wrist']=num(p.get('bowler_wrist')) if flag(p.get('bowler_visible')) else None;r['distance']=num(p.get('batter_distance')) if flag(p.get('batter_visible')) else None
    # Tail report is an independent diagnostic. It is never appended or used to verify contact.
    tail=None
    if tail_path:
        t=load(tail_path)
        if t.get('dataset')!=d['id'] or t.get('event')!=ev or t.get('retained_span')!=[min(points),max(points)] or t.get('retained_observations')!=len(points) or t.get('phase')!=pr.get('automatic'):
            raise ValueError('Tail report identity or phase mismatch')
        tail=dict(raw_image_tail_chains=t.get('raw_image_tail_chains',[]),possible_smooth_extensions=t.get('possible_smooth_extensions',[]),interpretation='Unassociated raw-image hypotheses; never joined to retained flight')
        for chain in tail['raw_image_tail_chains']:
            if chain.get('frames')!=[p['frame'] for p in chain['points']]:raise ValueError('Invalid tail chain')
        for p in [p for c in tail['raw_image_tail_chains'] for p in c['points']]+tail['possible_smooth_extensions']:
            if not(max(points)<p['frame']<start+n and 0<=p['x']<w and 0<=p['y']<h and 0<=p['confidence']<=1):raise ValueError('Invalid tail evidence')
    proposals=partial_intervals(rows,fps)
    decision=dict(status='unresolved',reason='No unique supported partial interval')
    if prior:
        if len({r['block'] for r in rows if prior[0]<=r['frame']<=prior[1]})==1:
            decision=dict(status='provisional_complete',start=prior[0],end=prior[1],reason=reason)
    elif len(proposals)==1:decision=proposals[0]
    interval=(decision['start'],decision['end']) if 'start' in decision else None
    local=bounce.hypotheses(rows,fps,h)
    eligible=bounce.hypotheses(rows,fps,h,interval) if interval else []
    audit=[];byframe={r['frame']:r for r in rows}
    for c in csvread(base/'bounce_candidates.csv'):
        f=int(c['candidate_frame']);r=byframe.get(f)
        if r is None or math.hypot(float(c['x'])-r['x'],float(c['y'])-r['y'])>2:raise ValueError('Original candidate mismatch')
        status='phase_unresolved' if interval is None else 'outside_inferred_interval' if not interval[0]<=f<=interval[1] else 'repeat_timing_uncertain' if r['near_repeat'] or flag(c.get('possible_near_repeat')) else 'image_motion_supported_only' if any(p['candidate_frame']==f for p in eligible) else 'no_supported_local_reversal'
        audit.append(dict(rank=int(c['rank']),frame=f,status=status))
    for r in rows:r['in_inferred_interval']=bool(interval and interval[0]<=r['frame']<=interval[1])
    report=dict(dataset=d['id'],event=ev,algorithm='TFIS V4 evidence-fusion pilot',decision=decision,partial_proposals=proposals,retained_original_count=len(rows),inferred_interval_observations=sum(r['in_inferred_interval'] for r in rows),camera_failed_frames=failures,local_motion_hypotheses=local,interval_motion_hypotheses=eligible,original_candidate_audit=audit,tail_diagnostics=tail,delivery_classification='unresolved',verified_release=False,verified_contact=False,verified_ground_contacts=0,publication='none; no automatic selection or metric mapping',source_sha256=hashlib.sha256((base/'original.mp4').read_bytes()).hexdigest())
    out.mkdir(parents=True,exist_ok=False)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    with (out/'phase_observations.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(report,indent=2));print('Output:',out)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--dataset');g.add_argument('--zip',type=Path);p.add_argument('--phase-report',type=Path,required=True);p.add_argument('--tail-report',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    out=a.out or Path('data/tfis_v4_pilot')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if a.dataset:
        if not re.fullmatch(r'[A-Za-z0-9_-]+',a.dataset):p.error('Invalid dataset ID')
        run(Path('data/results')/a.dataset,a.phase_report,a.tail_report,out)
    else:
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            with zipfile.ZipFile(a.zip) as z:
                if any(not (root/n).resolve().is_relative_to(root.resolve()) for n in z.namelist()):raise ValueError('Unsafe ZIP entry')
                z.extractall(root)
            run(root,a.phase_report,a.tail_report,out)
if __name__=='__main__':main()

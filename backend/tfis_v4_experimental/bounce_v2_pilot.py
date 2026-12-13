"""Experimental bounce-motion audit. No publication or changes to saved analysis.
Requires tfis_v33_pilot.py (camera alignment helper) in the same directory.
An image-plane reversal is not proof of ground contact or full toss classification.
"""
import argparse, csv, json, math, re, tempfile, zipfile
from pathlib import Path
from datetime import datetime
import numpy as np
try:
    from tfis_v33_pilot import decode, load_rows, save_rows
except ImportError as exc:
    raise SystemExit('Keep tfis_v33_pilot.py in the same folder as this script. '+str(exc))


def phase_interval(report_path, dataset, event, points):
    if report_path is None:
        return None, 'No phase report supplied'
    report = json.loads(report_path.read_text(encoding='utf-8-sig'))
    if report.get('dataset') != dataset or report.get('event') != event:
        raise ValueError('Phase report belongs to another dataset or event')
    rows = load_rows(report_path.parent/'phase_observations.csv')
    byframe = {int(r['frame']):r for r in rows}
    if len(byframe)!=len(rows) or set(byframe)!=set(points):
        raise ValueError('Phase observation frames do not match saved trajectory')
    for f,p in points.items():
        if any(not math.isclose(float(byframe[f][k]),float(p[k]),abs_tol=1e-5,rel_tol=0) for k in ('x','y','confidence')):
            raise ValueError('Phase observation coordinates do not match saved trajectory')
    dec=report.get('automatic') or {}
    if dec.get('status')!='provisional':
        return None, 'Automatic phase interval unresolved: '+str(dec.get('reason',''))
    a,b=dec['start'],dec['end']
    if type(a)!=int or type(b)!=int or a not in points or b not in points or a>=b:
        raise ValueError('Invalid automatic phase interval')
    return (a,b), 'Provisional automatic phase interval; physical boundaries unverified'


def stabilize(points, align, repeat, start, first, last):
    # Every failure starts a new independent reference block. No interpolation.
    out=[]; A=np.eye(3); block=0
    for loc in range(first,last+1):
        if loc!=first:
            M=align.get(loc)
            if M is None: block+=1; A=np.eye(3)
            else: A=M@A
        f=loc+start
        if f not in points: continue
        p=points[f]
        q=np.linalg.solve(A,np.array([float(p['x']),float(p['y']),1.]))
        if not np.isfinite(q).all() or abs(q[2])<1e-9: raise ValueError('Invalid aligned coordinate')
        out.append(dict(frame=f,x=float(p['x']),y=float(p['y']),confidence=float(p['confidence']),block=block,near_repeat=bool(repeat[loc]),stable_x=float(q[0]/q[2]),stable_y=float(q[1]/q[2])))
    return out


def hypotheses(rows,fps,height,interval=None):
    # Local two-sided image-motion support, with conservative fixed pilot thresholds.
    # Image y grows downwards. Camera alignment does not recover 3D height.
    usable=[r for r in rows if not r['near_repeat'] and (interval is None or interval[0]<=r['frame']<=interval[1])]
    horizon=max(2,int(math.floor(.20*fps)))
    max_gap=max(1,int(math.floor(.10*fps+1e-8)))
    min_move=max(3.,.006*height); min_speed=.10*height
    result=[]
    for i,c in enumerate(usable):
        before=[r for r in usable[:i] if r['block']==c['block'] and c['frame']-r['frame']<=horizon]
        after=[r for r in usable[i+1:] if r['block']==c['block'] and r['frame']-c['frame']<=horizon]
        if len(before)<2 or len(after)<2: continue
        # Nearest two independent observations on each side, not a distant angle.
        left=before[-2:]+[c]; right=[c]+after[:2]; sample=left+right[1:]
        if any(b['frame']-a['frame']>max_gap for a,b in zip(sample,sample[1:])):continue
        ly=np.array([r['stable_y'] for r in left]); ry=np.array([r['stable_y'] for r in right])
        dy1=float(ly[-1]-ly[0]); dy2=float(ry[0]-ry[-1])
        if min(dy1,dy2)<min_move or np.any(np.diff(ly)<-2) or np.any(np.diff(ry)>2):continue
        t1=np.array([r['frame'] for r in left])/fps; t2=np.array([r['frame'] for r in right])/fps
        v1=float(np.polyfit(t1,ly,1)[0]);v2=float(np.polyfit(t2,ry,1)[0])
        if v1<min_speed or v2>-min_speed:continue
        result.append(dict(candidate_frame=c['frame'],x=c['x'],y=c['y'],before_frames=[r['frame'] for r in left[:-1]],after_frames=[r['frame'] for r in right[1:]],camera_block=c['block'],incoming_y_px_s=v1,outgoing_y_px_s=v2,mean_confidence=float(np.mean([r['confidence'] for r in sample])),interpretation='Apparent down-to-up image motion; not ground contact'))
    return result


def run(root,out,phase_report):
    d=json.loads((root/'summary.json').read_text(encoding='utf-8-sig'))
    if len(d['events'])!=1:raise ValueError('This pilot expects one Quick Analysis delivery')
    e=d['events'][0]; info=d['video']; fps=float(info['fps']); w,h=int(info['width']),int(info['height']); start=round(float(e['start'])*fps)
    if not 0<fps<=120 or w<=0 or h<=0 or not re.fullmatch(r'[A-Za-z0-9_-]+',e['event']):raise ValueError('Invalid source metadata')
    base=root/e['event']; points_list=load_rows(base/'points.csv'); points={int(p['frame']):p for p in points_list}
    if not points or len(points)!=len(points_list):raise ValueError('Empty or duplicate observations')
    for f,p in points.items():
        x,y,c=(float(p[k]) for k in ('x','y','confidence'))
        if not (start<=f<start+int(e['frames']) and 0<=x<w and 0<=y<h and 0<=c<=1):raise ValueError('Invalid saved point')
    first,last=min(points)-start,max(points)-start
    if last-first+1>480:raise ValueError('Pilot limited to 480-frame span')
    interval,phase_reason=phase_interval(phase_report,d['id'],e['event'],points)
    _,align,repeat=decode(base/'original.mp4',first,last,info)
    rows=stabilize(points,align,repeat,start,first,last)
    local=hypotheses(rows,fps,h)
    eligible=hypotheses(rows,fps,h,interval) if interval else []
    by_frame={r['frame']:r for r in rows}
    audit=[]
    for c in load_rows(base/'bounce_candidates.csv'):
        f=int(c['candidate_frame']); r=by_frame.get(f)
        if r is None or math.hypot(float(c['x'])-r['x'],float(c['y'])-r['y'])>2:raise ValueError('Original candidate does not match saved point')
        if interval and not interval[0]<=f<=interval[1]: status='outside_provisional_flight'
        elif r['near_repeat'] or str(c.get('possible_near_repeat','')).lower()=='true':status='repeat_timing_uncertain'
        elif interval is None:status='phase_unresolved'
        elif any(p['candidate_frame']==f for p in eligible):status='motion_supported_only'
        else:status='no_supported_local_reversal'
        audit.append(dict(original_rank=int(c['rank']),candidate_frame=f,original_score=c['score'],status=status))
    report=dict(dataset=d['id'],event=e['event'],fps=fps,observations=len(rows),phase_interval=interval,phase_reason=phase_reason,independent_observations=sum(not r['near_repeat'] for r in rows),camera_failures=[k+start for k,v in align.items() if v is None],local_motion_hypotheses=local,phase_bounded_motion_hypotheses=eligible,original_candidate_audit=audit,delivery_classification='unresolved',verified_ground_contacts=0,publication='none; original files unchanged')
    out.mkdir(parents=True,exist_ok=False)
    save_rows(out/'stabilized_observations.csv',rows,['frame','x','y','confidence','block','near_repeat','stable_x','stable_y'])
    save_rows(out/'original_candidate_audit.csv',audit,['original_rank','candidate_frame','original_score','status'])
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2));print('Output:',out)


def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--dataset');g.add_argument('--zip',type=Path);p.add_argument('--phase-report',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    out=a.out or Path('data/bounce_v2_pilot')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if a.dataset:
        if not re.fullmatch(r'[A-Za-z0-9_-]+',a.dataset):p.error('Invalid dataset ID')
        run(Path('data/results')/a.dataset,out,a.phase_report)
    else:
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            with zipfile.ZipFile(a.zip) as z:
                if any(not (root/n).resolve().is_relative_to(root.resolve()) for n in z.namelist()):raise ValueError('Unsafe ZIP entry')
                z.extractall(root)
            run(root,out,a.phase_report)
if __name__=='__main__':main()

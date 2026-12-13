"""Read-only viewer of locally generated TFIS V4 experimental reports."""
import csv, json, hashlib, math, re
from pathlib import Path
from fastapi import HTTPException

ID = re.compile(r'^[A-Za-z0-9_-]+$')
RUN = re.compile(r'^\d{8}_\d{6}_\d{6}$')
def read_json(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def csv_rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def finite(v):
    n=float(v)
    if not math.isfinite(n): raise ValueError('Nonfinite coordinate')
    return n

def load_comparison(root,dataset,event):
    if not ID.fullmatch(dataset) or not ID.fullmatch(event): raise HTTPException(400,'Invalid identity')
    base=root/'data/results'/dataset
    if not (base/'summary.json').is_file(): raise HTTPException(404,'Dataset not found')
    d=read_json(base/'summary.json'); entries=[e for e in d['events'] if e['event']==event]
    if len(entries)!=1 or d['id']!=dataset: raise HTTPException(404,'Delivery not found')
    if not 1<=int(entries[0]['frames'])<=480: return {'status':'unsupported','reason':'TFIS V4 supports delivery clips of at most 480 frames.'}
    info=d['video']; w,h=int(info['width']),int(info['height']); fps=finite(info['fps']); start=round(finite(entries[0]['start'])*fps); end=start+int(entries[0]['frames'])-1
    event_dir=base/event
    original=csv_rows(event_dir/'points.csv'); points={int(p['frame']):p for p in original}
    if not points or len(points)!=len(original): return {'status':'unavailable','reason':'Missing or duplicate original observations.'}
    runs=root/'data/tfis_v4_pilot'; stale=False
    if not runs.is_dir(): return {'status':'not_run'}
    candidates=[]
    for folder in sorted(runs.iterdir(),reverse=True):
        if not folder.is_dir() or not RUN.fullmatch(folder.name):continue
        try:r=read_json(folder/'report.json')
        except (OSError,ValueError):continue
        if r.get('dataset')==dataset and r.get('event')==event:candidates.append((folder,r))
    if not candidates:return {'status':'not_run','reason':'No saved TFIS V4 report for this delivery. Run backend/tfis_match_batch.py with the dataset and event IDs, then reload evidence.'}
    with (event_dir/'original.mp4').open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    for folder,r in candidates:
        try:
            if r.get('algorithm')!='TFIS V4 evidence-fusion pilot' or r.get('source_sha256')!=digest:raise ValueError('Source changed')
            if r.get('verified_ground_contacts')!=0 or r.get('verified_release') is not False or r.get('verified_contact') is not False:raise ValueError('Unexpected evidence flags')
            if r.get('retained_original_count')!=len(points):raise ValueError('Observation count changed')
            dec=r['decision']; status=dec['status']; interval=None
            if status in ('partial','provisional_complete'):
                a,b=dec['start'],dec['end']
                if type(a)!=int or type(b)!=int or not start<=a<=b<=end:raise ValueError('Invalid interval')
                interval=(a,b)
            elif status!='unresolved':raise ValueError('Invalid status')
            obs=csv_rows(folder/'phase_observations.csv'); out=[]; seen=set()
            for p in obs:
                f=int(p['frame']); q=points[f]; x,y,c=map(finite,(p['x'],p['y'],p['confidence']))
                if f in seen or not start<=f<=end or not (0<=x<w and 0<=y<h and 0<=c<=1):raise ValueError('Invalid point')
                if any(abs(v-finite(q[k]))>1e-5 for v,k in zip((x,y,c),('x','y','confidence'))):raise ValueError('Original observations changed')
                seen.add(f); inside=bool(interval and interval[0]<=f<=interval[1]); repeat=p['near_repeat'].lower()=='true'
                if inside!=(p['in_inferred_interval'].lower()=='true'):raise ValueError('Interval mismatch')
                out.append(dict(frame=f,x=x,y=y,confidence=c,inside=inside,repeat=repeat,block=int(p['block'])))
            if seen!=set(points) or sum(p['inside'] for p in out)!=r['inferred_interval_observations']:raise ValueError('Coverage mismatch')
            audit=r['original_candidate_audit']; actual=csv_rows(event_dir/'bounce_candidates.csv')
            if sorted((int(c['rank']),int(c['candidate_frame'])) for c in actual)!=sorted((c['rank'],c['frame']) for c in audit):raise ValueError('Candidate ranks changed')
            hypotheses=[]
            for p in r['interval_motion_hypotheses']:
                f=p['candidate_frame']; q=next(q for q in out if q['frame']==f)
                if not q['inside'] or q['repeat'] or abs(finite(p['x'])-q['x'])>1e-5 or abs(finite(p['y'])-q['y'])>1e-5:raise ValueError('Invalid motion hypothesis')
                hypotheses.append({'frame':f,'x':q['x'],'y':q['y']})
            return dict(status='ready',run=folder.name,decision=dec,points=sorted(out,key=lambda p:p['frame']),hypotheses=hypotheses,audit=audit,width=w,height=h,first=start,last=end,verified_ground_contacts=0)
        except (OSError,ValueError,KeyError,TypeError,StopIteration,OverflowError):stale=True
    return {'status':'stale' if stale else 'not_run','reason':'Saved reports no longer match the source or current observations. Rerun the TFIS V4 pilot.'}

def register_tfis_view(app,root):
    @app.get('/api/tfis-v4/{dataset}/{event}')
    def tfis_view(dataset:str,event:str):return load_comparison(Path(root),dataset,event)

"""Read-only raw-image tail association audit. No trajectory or bounce publication.
Requires existing Camera V4 phase report and full native-ball audit, not model inference.
A coherent tail is only a detection hypothesis, not proof of bat contact.
"""
import argparse,csv,json,math,re,zipfile,tempfile
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np

def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dist(a,b):return math.hypot(a['x']-b['x'],a['y']-b['y'])
def point(r):return dict(frame=int(r['frame']),x=float(r['x']),y=float(r['y']),confidence=float(r['confidence']))
def flag(v):return str(v).lower()=='true'
def velocity(a,b):return np.array([b['x']-a['x'],b['y']-a['y']])/(b['frame']-a['frame'])
def compatible(v,u,ratio=2.5,cos=.85):
    n,m=np.linalg.norm(v),np.linalg.norm(u)
    return min(n,m)>0 and max(n,m)/min(n,m)<=ratio and np.dot(v,u)/(n*m)>=cos

def find_chains(rows,diag,fps):
    # Raw-image coherence only, NOT camera-stabilized physics. Bound candidate count.
    g=max(1,round(fps*.067)); limit=.15*diag*30/fps; floor=.007*diag*30/fps
    rows=sorted([p for p in rows if p['confidence']>=.30],key=lambda p:p['frame'])
    if len(rows)>300:raise ValueError('Too many tail candidates for this pilot')
    paths=[]
    def extend(chain):
        a=chain[-1]; nexts=[]
        for b in rows:
            dt=b['frame']-a['frame']
            if dt<=0 or dt>g:continue
            v=velocity(a,b); speed=np.linalg.norm(v)
            if not floor<=speed<=limit:continue
            if len(chain)>1 and not compatible(velocity(chain[-2],a),v):continue
            nexts.append(b)
        if len(paths)>5000:raise ValueError('Ambiguous candidate graph too large')
        if not nexts:
            if len(chain)>=3 and dist(chain[0],chain[-1])>=.035*diag:paths.append(chain)
        else:
            for b in nexts:extend(chain+[b])
    for a in rows:extend([a])
    ids=lambda c:tuple((p['frame'],p['x'],p['y']) for p in c)
    unique={ids(c):c for c in paths}; maximal=[]
    for k,c in unique.items():
        if any(len(o)>len(k) and any(o[i:i+len(k)]==k for i in range(len(o)-len(k)+1)) for o in unique):continue
        maximal.append(c)
    return sorted(maximal,key=lambda c:(-len(c),c[0]['frame']))

def run(root,phase_path,native_path,out):
    d=load(root/'summary.json'); events=d['events']; info=d['video']; fps=float(info['fps']); w,h=int(info['width']),int(info['height']); diag=math.hypot(w,h)
    if len(events)!=1 or not 0<fps<=120:raise ValueError('One quick delivery required')
    e=events[0]; ev=e['event']; start=round(float(e['start'])*fps); n=int(e['frames'])
    if not re.fullmatch(r'[A-Za-z0-9_-]+',ev) or not 1<=n<=480:raise ValueError('Invalid quick clip metadata')
    base=root/ev; points=[point(r) for r in readcsv(base/'points.csv')]; points.sort(key=lambda p:p['frame']); by={p['frame']:p for p in points}
    pr,nr=load(phase_path),load(native_path)
    for r in (pr,nr):
        if r.get('dataset')!=d['id'] or r.get('event')!=ev:raise ValueError('Audit identity mismatch')
    obs=readcsv(phase_path.parent/'phase_observations.csv'); om={int(r['frame']):r for r in obs}
    if len(om)!=len(obs) or len(by)!=len(points) or set(by)!=set(om):raise ValueError('Phase frames mismatch')
    for p in points:
        if dist(p,point(om[p['frame']]))>1e-5 or abs(p['confidence']-float(om[p['frame']]['confidence']))>1e-5:raise ValueError('Phase coordinates mismatch')
    audit=nr.get('native_ball_audit',{})
    if audit.get('frames_tested')!=n:raise ValueError('Native audit frame count mismatch')
    raw=[point(r) for r in readcsv(native_path.parent/'native_ball_candidates.csv')]
    for p in raw+points:
        if not(start<=p['frame']<start+n and 0<=p['x']<w and 0<=p['y']<h and 0<=p['confidence']<=1):raise ValueError('Invalid coordinate')
    overlap=sum(any(r['frame']==p['frame'] and dist(p,r)<=2 for r in raw) for p in points)
    if overlap<max(3,math.ceil(.5*len(points))):raise ValueError('Native detections do not match retained trajectory sufficiently')
    # Decode true images and reject near repeats, including the tail beyond phase audit.
    cap=cv2.VideoCapture(str(base/'original.mp4')); frames={}; repeats=set(); prev=None
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.02:raise ValueError('Clip FPS mismatch')
        for i in range(n):
            ok,im=cap.read()
            if not ok or im.shape[:2]!=(h,w):raise ValueError('Clip dimensions or length mismatch')
            f=i+start; g=cv2.cvtColor(cv2.resize(im,(min(w,640),round(h*min(w,640)/w))),cv2.COLOR_BGR2GRAY)
            if prev is not None and np.mean(cv2.absdiff(prev,g))<.65:repeats.add(f)
            frames[f]=im;prev=g
        if cap.read()[0]:raise ValueError('Clip longer than summary')
    finally:cap.release()
    end=points[-1]['frame']; tail=[p for p in raw if p['frame']>end]; independent=[p for p in tail if p['frame'] not in repeats]
    chains=find_chains(independent,diag,fps)
    previous=[p for p in points if p['frame'] not in repeats and not flag(om[p['frame']]['near_repeat'])]
    continuation=[]
    if len(previous)>=3:
        a,b,c=previous[-3:]; v=velocity(b,c)
        if compatible(velocity(a,b),v,ratio=3,cos=.7):
            for p in independent:
                dt=p['frame']-c['frame']
                if not 0<dt<=max(2,round(.1*fps)) or p['confidence']<.30:continue
                u=velocity(c,p)
                if compatible(v,u,ratio=3,cos=.85) and np.linalg.norm((np.array([p['x']-c['x'],p['y']-c['y']])-v*dt))<=max(.009*diag,.65*np.linalg.norm(v*dt)):
                    continuation.append(p)
    report=dict(dataset=d['id'],event=ev,retained_span=[points[0]['frame'],end],native_overlap=overlap,retained_observations=len(points),tail_candidate_frames=sorted({p['frame'] for p in tail}),tail_near_repeats=sorted({p['frame'] for p in tail}&repeats),raw_image_tail_chains=[dict(frames=[p['frame'] for p in c],points=c,interpretation='Coherent raw-image detections; not associated with the retained delivery') for c in chains],possible_smooth_extensions=continuation,phase=pr.get('automatic'),release_and_contact_verified=False,verified_ground_contacts=0,publication='none; original files unchanged')
    out.mkdir(parents=True,exist_ok=False);(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    # Individual image panels, no connecting line across possible contact or camera gaps.
    selected=sorted(set([p['frame'] for p in points[-3:]]+[p['frame'] for p in tail])); panels=[]
    chain_keys={(p['frame'],p['x'],p['y']) for c in chains for p in c}; ext_keys={(p['frame'],p['x'],p['y']) for p in continuation}
    for f in selected:
        im=frames[f].copy()
        for p in ([by[f]] if f in by else [p for p in tail if p['frame']==f]):
            k=(f,p['x'],p['y']); color=(80,220,80) if f in by else (255,200,0) if k in chain_keys else (0,165,255) if k in ext_keys else (180,180,180)
            cv2.circle(im,(round(p['x']),round(p['y'])),12,color,2);cv2.putText(im,f"{p['confidence']:.2f}",(round(p['x'])+14,max(20,round(p['y']))),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
        im=cv2.resize(im,(320,180)); panel=cv2.copyMakeBorder(im,0,25,0,0,cv2.BORDER_CONSTANT,value=(30,30,30));cv2.putText(panel,f"Frame {f} | {'repeat' if f in repeats else 'retained' if f in by else 'raw tail'}",(5,198),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1);panels.append(panel)
    if panels:
        while len(panels)%3:panels.append(np.zeros_like(panels[0]))
        if not cv2.imwrite(str(out/'tail_review.jpg'),np.vstack([np.hstack(panels[i:i+3]) for i in range(0,len(panels),3)])):raise IOError('Cannot save review')
    print(json.dumps(report,indent=2));print('Output:',out)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--dataset');g.add_argument('--zip',type=Path);p.add_argument('--phase-report',type=Path,required=True);p.add_argument('--native-report',type=Path,required=True);p.add_argument('--out',type=Path);a=p.parse_args();out=a.out or Path('data/trajectory_tail_pilot')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if a.dataset:
        if not re.fullmatch(r'[A-Za-z0-9_-]+',a.dataset):p.error('Invalid dataset ID')
        run(Path('data/results')/a.dataset,a.phase_report,a.native_report,out)
    else:
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            with zipfile.ZipFile(a.zip) as z:
                if any(not (root/n).resolve().is_relative_to(root.resolve()) for n in z.namelist()):raise ValueError('Unsafe ZIP entry')
                z.extractall(root)
            run(root,a.phase_report,a.native_report,out)
if __name__=='__main__':main()

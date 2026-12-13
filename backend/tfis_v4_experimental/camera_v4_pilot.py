"""Camera V4 pilot: conservative wide-field fallback for zoom/pan. Read-only on inputs.
Keep tfis_v33_pilot.py and bounce_v2_pilot.py alongside this file.
No physical ground contact or automatic delivery classification is inferred.
"""
import argparse, json, math, tempfile, zipfile, re
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
import tfis_v33_pilot as phase
import bounce_v2_pilot as bounce

BASE=phase.step_alignment

def samples(a):
    h,w=a.shape; parts=[]
    # Spread features across the field; exclude broadcast graphics and the central player corridor.
    for iy in range(4):
        for ix in range(6):
            x0,x1=round(w*(.04+.92*ix/6)),round(w*(.04+.92*(ix+1)/6))
            y0,y1=round(h*(.14+.65*iy/4)),round(h*(.14+.65*(iy+1)/4))
            if ix in (2,3):continue
            roi=a[y0:y1,x0:x1]; p=cv2.goodFeaturesToTrack(roi, maxCorners=35,qualityLevel=.005,minDistance=5,blockSize=5)
            if p is not None:parts.append(p.reshape(-1,2)+np.array([x0,y0],np.float32))
    return np.vstack(parts).astype(np.float32) if parts else np.empty((0,2),np.float32)

def fit(P,Q,w,h):
    if len(P)<20:return None
    order=np.random.default_rng(42).permutation(len(P)); n=int(.7*len(P)); tr,te=order[:n],order[n:]
    M,I=cv2.estimateAffinePartial2D(P[tr],Q[tr],method=cv2.RANSAC,ransacReprojThreshold=1.8,maxIters=2000,confidence=.995)
    if M is None or I is None or not np.isfinite(M).all():return None
    good=I.ravel().astype(bool); p=P[tr][good]
    if len(p)<10 or len(te)<6 or good.mean()<.65:return None
    if np.ptp(p[:,0])<.35*w or np.ptp(p[:,1])<.15*h:return None
    if not (np.sum(p[:,0]<.4*w)>=3 and np.sum(p[:,0]>.6*w)>=3):return None
    err=np.linalg.norm(P[te]@M[:,:2].T+M[:,2]-Q[te],axis=1)
    if np.median(err)>1.5 or np.mean(err<=2.5)<.8:return None
    accepted=P[te][err<=2.5]
    if len(accepted)<5 or np.ptp(accepted[:,0])<.25*w:return None
    scale=np.hypot(M[0,0],M[1,0]);angle=abs(math.atan2(M[1,0],M[0,0]))
    if not (.85<=scale<=1.18 and angle<=.12):return None
    return np.vstack([M,[0.,0.,1.]])

def lk(a,b):
    h,w=a.shape;p=samples(a)
    if len(p)<20:return None
    params=dict(winSize=(31,31),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.01))
    q,s,_=cv2.calcOpticalFlowPyrLK(a,b,p.reshape(-1,1,2),None,**params)
    if q is None:return None
    back,t,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**params)
    if back is None:return None
    Q=q.reshape(-1,2);keep=(s.ravel()==1)&(t.ravel()==1)&(np.linalg.norm(p-back.reshape(-1,2),axis=1)<=.8)
    keep &= (Q[:,0]>=0)&(Q[:,0]<w)&(Q[:,1]>=0)&(Q[:,1]<h)
    return fit(p[keep],Q[keep],w,h)

def sift(a,b):
    h,w=a.shape;mask=np.zeros_like(a);mask[round(.14*h):round(.79*h),round(.04*w):round(.35*w)]=255;mask[round(.14*h):round(.79*h),round(.65*w):round(.96*w)]=255
    detector=cv2.SIFT_create(nfeatures=800,contrastThreshold=.015)
    k1,d1=detector.detectAndCompute(a,mask);k2,d2=detector.detectAndCompute(b,mask)
    if d1 is None or d2 is None or min(len(d1),len(d2))<20:return None
    bf=cv2.BFMatcher(cv2.NORM_L2)
    def pairs(x,y):return {m.queryIdx:m.trainIdx for m,n in (q for q in bf.knnMatch(x,y,k=2) if len(q)==2) if m.distance<.72*n.distance}
    f,r=pairs(d1,d2),pairs(d2,d1);mut=[(i,j) for i,j in f.items() if r.get(j)==i]
    P=np.array([k1[i].pt for i,j in mut],np.float32);Q=np.array([k2[j].pt for i,j in mut],np.float32)
    return fit(P,Q,w,h)

def symmetric(a,b,fn):
    M=fn(a,b)
    if M is None:return None
    R=fn(b,a)
    if R is None:return None
    h,w=a.shape;pts=np.array([[.2*w,.25*h,1],[.8*w,.25*h,1],[.2*w,.7*h,1],[.8*w,.7*h,1],[.5*w,.5*h,1]])
    error=np.linalg.norm((pts@(R@M).T)[:,:2]-pts[:,:2],axis=1)
    return M if np.max(error)<=2.5 else None

def improved(a,b):
    M=BASE(a,b)
    if M is not None:return M,'baseline'
    for fn,name in [(lk,'wide_lk'),(sift,'sift')]:
        M=symmetric(a,b,fn)
        if M is not None:return M,name
    return None,'failed'

def decode(video,first,last,info):
    cap=cv2.VideoCapture(str(video));frames={};align={};repeat={};methods={};prev=None
    try:
        w,h=int(info['width']),int(info['height']);rw=min(w,640);rh=round(h*rw/w);S=np.diag([rw/w,rh/h,1.]);inv=np.linalg.inv(S)
        for f in range(last+1):
            ok,im=cap.read()
            if not ok or im.shape[:2]!=(h,w):raise ValueError(f'Cannot read expected frame {f}')
            if f<first:continue
            g=cv2.cvtColor(cv2.resize(im,(rw,rh)),cv2.COLOR_BGR2GRAY)
            if prev is not None:
                M,method=improved(prev,g);align[f]=None if M is None else inv@M@S;methods[f]=method
                repeat[f]=bool(np.mean(cv2.absdiff(prev,g))<.65)
            else:repeat[f]=False
            frames[f]=im;prev=g
    finally:cap.release()
    return frames,align,repeat,methods

def run(root,out):
    d=json.loads((root/'summary.json').read_text(encoding='utf-8-sig'));e=d['events'][0];info=d['video'];fps=float(info['fps']);start=round(float(e['start'])*fps)
    if len(d['events'])!=1 or not re.fullmatch(r'[A-Za-z0-9_-]+',e['event']):raise ValueError('One quick delivery required')
    base=root/e['event']; rows=phase.load_rows(base/'points.csv');pts={int(r['frame']):r for r in rows}
    if not pts or len(pts)!=len(rows):raise ValueError('Invalid points')
    first,last=min(pts)-start,max(pts)-start
    if not 0<=first<=last<int(e['frames']) or last-first+1>480:raise ValueError('Invalid retained span')
    _,align,repeat,methods=decode(base/'original.mp4',first,last,info)
    stable=bounce.stabilize(pts,align,repeat,start,first,last); local=bounce.hypotheses(stable,fps,int(info['height']))
    report=dict(dataset=d['id'],observations=len(rows),baseline_accepted=sum(v=='baseline' for v in methods.values()),fallback_accepted=sum(v in ('wide_lk','sift') for v in methods.values()),steps=len(methods),remaining_failures=[f+start for f,m in methods.items() if m=='failed'],methods={f+start:m for f,m in methods.items()},local_motion_hypotheses=local,delivery_classification='unresolved',publication='none; existing results unchanged')
    out.mkdir(parents=True,exist_ok=False);(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');phase.save_rows(out/'stabilized_observations.csv',stable,list(stable[0]));print(json.dumps(report,indent=2));print('Output:',out)

def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--dataset');g.add_argument('--zip',type=Path);p.add_argument('--out',type=Path);p.add_argument('--phase',action='store_true',help='Run existing pose-based TFIS V3.3 using recovered camera alignment instead');p.add_argument('--pose-model',default='yolov8n-pose.pt');p.add_argument('--ball-model',type=Path,help='Optional full native-frame audit during phase inference');a=p.parse_args()
    out=a.out or Path('data/camera_v4_pilot')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    def dispatch(root):
        if a.phase:
            phase.step_alignment=lambda x,y:improved(x,y)[0]
            phase.decode=lambda *args:decode(*args)[:3]
            phase.run(root,out,a.pose_model,None,False,ball_path=a.ball_model)
        else:run(root,out)
    if a.dataset:
        if not re.fullmatch(r'[A-Za-z0-9_-]+',a.dataset):p.error('Invalid dataset ID')
        dispatch(Path('data/results')/a.dataset)
    else:
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            with zipfile.ZipFile(a.zip) as z:
                if any(not (root/n).resolve().is_relative_to(root.resolve()) for n in z.namelist()):raise ValueError('Unsafe ZIP entry')
                z.extractall(root)
            dispatch(root)
if __name__=='__main__':main()

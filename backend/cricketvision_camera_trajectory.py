"""Display-only camera-aligned observed trails; does not alter analytical results."""
import math
from pathlib import Path
import cv2
import numpy as np

MAX_SPAN = 180

def step_alignment(a, b):
    """Estimate small adjacent-frame camera motion from peripheral field features.
    Independent held-out feature checks; conservative failure returns None.
    Inputs grayscale, at original or reduced resolution.
    """
    h,w=a.shape
    mask=np.zeros_like(a)
    mask[int(.20*h):int(.80*h), :int(.33*w)]=255
    mask[int(.20*h):int(.80*h), int(.70*w):]=255
    # Avoid the overlay/logo and score strip; no player-centred fitting.
    p=cv2.goodFeaturesToTrack(a, maxCorners=450, qualityLevel=.005, minDistance=5, mask=mask, blockSize=5)
    if p is None or len(p)<12: return None
    params=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    q,s,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,**params)
    if q is None: return None
    back,t,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**params)
    if back is None: return None
    P,Q=p.reshape(-1,2),q.reshape(-1,2)
    keep=(s.ravel()==1)&(t.ravel()==1)&(np.linalg.norm(P-back.reshape(-1,2),axis=1)<=.8)
    keep &= (Q[:,0]>=0)&(Q[:,0]<w)&(Q[:,1]>=0)&(Q[:,1]<h)
    P,Q=P[keep],Q[keep]
    if len(P)<12: return None
    rng=np.random.default_rng(42); order=rng.permutation(len(P)); n=int(.7*len(P)); train,test=order[:n],order[n:]
    M,I=cv2.estimateAffinePartial2D(P[train],Q[train],method=cv2.RANSAC,ransacReprojThreshold=1.5,maxIters=1500,confidence=.995)
    if M is None or I is None or not np.isfinite(M).all(): return None
    good=I.ravel().astype(bool)
    if good.sum()<7 or len(test)<4: return None
    span=np.ptp(P[train][good],axis=0)
    err=np.linalg.norm(P[test]@M[:,:2].T+M[:,2]-Q[test],axis=1)
    scale=np.hypot(M[0,0],M[1,0]); angle=abs(math.atan2(M[1,0],M[0,0]))
    if not (.87<=scale<=1.15 and angle<.10 and span[0]>=.35*w and span[1]>=.12*h and np.median(err)<=1.4 and np.mean(err<=2)>=.75): return None
    return np.vstack([M,[0.,0.,1.]])

def make_trail(video, event, width, height):
    points={}
    for p in (event.get('advanced') or {}).get('trajectory') or []:
        f=p.get('frame'); x=p.get('x'); y=p.get('y')
        if not isinstance(f,int) or not isinstance(x,(int,float)) or not isinstance(y,(int,float)) or not math.isfinite(x) or not math.isfinite(y) or not(0<=x<width and 0<=y<height): continue
        points[f]=p
    empty={'frames':{},'accepted_steps':0,'total_steps':0,'method':'camera-aligned observations; no physical reconstruction'}
    if not points: return empty
    first,last=min(points),max(points)
    if first<0 or last-first+1>MAX_SPAN: return {**empty,'reason':'Tracking span exceeds bounded display alignment; current marker only'}
    cap=cv2.VideoCapture(str(video)); prev=None; history=[]; output={}; accepted=0
    try:
        if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES,first): return empty
        # Match at reduced resolution; projection is converted to original pixels.
        rw=min(640,width); rh=max(1,round(height*rw/width)); S=np.diag([rw/width,rh/height,1.]); inv=np.linalg.inv(S)
        for f in range(first,last+1):
            ok,img=cap.read()
            if not ok or img.shape[:2]!=(height,width) or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-(f+1))>.5: return empty
            gray=cv2.cvtColor(cv2.resize(img,(rw,rh)),cv2.COLOR_BGR2GRAY)
            if prev is not None:
                M=step_alignment(prev,gray)
                if M is None: history=[]
                else:
                    accepted+=1; A=inv@M@S
                    transformed=[]
                    for p in history:
                        x,y,_=A@np.array([p['x'],p['y'],1.])
                        if 0<=x<width and 0<=y<height:
                            transformed.append({**p,'x':float(x),'y':float(y)})
                    history=transformed
            if f in points: history.append(dict(points[f]))
            # No extrapolated positions: only measured centers mapped between frames.
            # A gap in camera alignment breaks the displayed history.
            output[str(f)]=[dict(p) for p in history]
            prev=gray
    finally: cap.release()
    return {'frames':output,'accepted_steps':accepted,'total_steps':last-first,'method':'camera-aligned observations; no physical reconstruction'}

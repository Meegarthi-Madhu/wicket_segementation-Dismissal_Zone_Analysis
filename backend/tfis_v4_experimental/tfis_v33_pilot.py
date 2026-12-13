"""TFIS V3.3 research pilot: independent person-pose boundary evidence, never publishes results.
Camera step alignment adapted verbatim from CricketVisionAI v2.0-rc2, teammate module
web_v19/backend/camera_trajectory.py (display-only source; here diagnostics/role association only).
COCO human pose is separate from the four-landmark cricket-pitch pose model.
"""
import argparse, csv, json, math, tempfile, zipfile
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np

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

# All thresholds below are pilot heuristics, not measured cricket accuracy.
# Distances are normalized by the relevant person's bounding-box height.

def load_rows(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def save_rows(path, rows, fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def centre(p):
    x1,y1,x2,y2=p['box'];return np.array([(x1+x2)/2,(y1+y2)/2])

def height(p):return max(1.,float(p['box'][3]-p['box'][1]))

def distance(point, person):
    x,y=point;x1,y1,x2,y2=person['box'];return math.hypot(max(x1-x,0,x-x2),max(y1-y,0,y-y2))/height(person)

def wrist_dist(point,person):
    ds=[np.linalg.norm(np.asarray(point)-p[:2])/height(person) for p in person['kp'][9:11] if p[2]>=.40 and np.isfinite(p).all()]
    return float(min(ds)) if ds else None

def associate(old,people,A):
    if old is None:return None
    c=centre(old);h=height(old)
    if A is not None:
        c=(A@np.r_[c,1])[:2];h*=float(np.hypot(A[0,0],A[1,0]))
    choices=[]
    for p in people:
        scale=height(p)/h
        if not .55<=scale<=1.8:continue
        cost=float(np.linalg.norm(centre(p)-c)/h+.35*abs(math.log(scale)))
        if cost <= (.60 if A is not None else .35):choices.append((cost,p))
    choices.sort(key=lambda t:t[0])
    if not choices or (len(choices)>1 and choices[1][0]-choices[0][0]<.15):return None
    return choices[0][1]

def seed_roles(point,people,w,h):
    # End-on camera assumption: bowler closer/lower in frame than striker.
    # Never use player jersey colours, fixture IDs or annotated frame numbers.
    candidates=[]
    for bowler in people:
        d=wrist_dist(point,bowler)
        if d is None or d>.38:continue
        bx,by=centre(bowler)
        if not .20*w<bx<.80*w or by<.40*h:continue
        for batter in people:
            if batter is bowler:continue
            sx,sy=centre(batter)
            if not (.12*h<by-sy<.65*h and abs(sx-bx)<.20*w):continue
            if height(batter)<.25*height(bowler) or height(batter)>1.3*height(bowler):continue
            # Striker nearest along pitch axis ahead of the bowler, not keeper further away.
            score=d+abs(sx-bx)/w+.55*(by-sy)/h
            candidates.append((score,bowler,batter))
    candidates.sort(key=lambda t:t[0])
    if not candidates:return None,None
    if len(candidates)>1 and candidates[1][0]-candidates[0][0]<.045:return None,None
    return candidates[0][1:]

def infer_retreat_pattern(rows,fps):
    """Development-only approach/retreat/interaction hypothesis.
    Uses no manual reference frames. Abstains without a unique supported pattern.
    Thresholds are exploratory and were selected after inspecting one clip.
    The result is an image-space approach interval, NOT physical release/contact.
    """
    rr=[r for r in rows if not r['near_repeat']]
    def fail(reason,options=None):
        return dict(status='abstain',reason=reason,interval_candidates=options or [],method='approach-retreat-approach-v1')
    if len(rr)<9 or any(r.get('batter_distance') is None for r in rr):return fail('Insufficient continuous striker observations')
    fs=[r['frame'] for r in rr]; ds=np.array([r['batter_distance'] for r in rr],float)
    if not np.isfinite(ds).all():return fail('Invalid distances')
    gap=max(2,round(fps*.15)); options=[]
    # Boundaries use local extrema and sustained trends; near duplicates do not vote.
    def trend(vals,sign):
        delta=np.diff(vals)*sign
        return len(delta)>=2 and np.mean(delta>=-.025)>=.8
    for peak in range(3,len(rr)-5):
        if ds[peak]<.45 or ds[peak]<ds[peak-1] or ds[peak]<=ds[peak+1]:continue
        # Require earlier approach, followed by substantial retreat.
        lo=max(1,peak-round(fps*.6)); valley=lo+int(np.argmin(ds[lo:peak]))
        if peak-valley<2 or ds[peak]-ds[valley]<.20 or not trend(ds[valley:peak+1],1):continue
        if ds[max(0,valley-3)]-ds[valley]<.15:continue
        start=peak+1
        # Observed wrist proximity before the reversal, not a stale predicted wrist.
        recent=[r for r in rr[:start] if 0<=fs[start]-r['frame']<=max(3,round(fps*.30)) and r.get('bowler_wrist') is not None and r['bowler_wrist']<=.38]
        if not recent:continue
        for low in range(start+2,len(rr)-2):
            if fs[low]-fs[start]>round(fps*1.7):break
            if ds[low]>.18 or ds[peak]-ds[low]<.30:continue
            if ds[low]>ds[low-1] or ds[low]>ds[low+1]:continue
            if not trend(ds[peak:low+1],-1):continue
            # Keep the contiguous closest-region plateau, then require departure.
            end=low
            while end+1<len(rr) and ds[end+1]<=ds[low]+.03:end+=1
            horizon=min(len(rr)-1,end+max(3,round(fps*.4)))
            if horizon-end<2 or ds[horizon]-ds[low]<.15 or not trend(ds[end:horizon+1],1):continue
            if any(y-x>gap for x,y in zip(fs[valley:horizon],fs[valley+1:horizon+1])):continue
            if any(r.get('camera_step_ok') is False for r in rows if fs[peak]<r['frame']<=fs[horizon]):continue
            options.append(dict(start=fs[start],end=fs[end],reversal_frame=fs[peak],closest_frame=fs[low],minimum_distance=float(ds[low]),departure_supported_through=fs[horizon],last_wrist_support=recent[-1]['frame']))
    unique={(o['start'],o['end']):o for o in options}
    if len(unique)!=1:return fail('No unique supported approach interval',list(unique.values()))
    o=next(iter(unique.values()))
    return dict(status='provisional',**o,method='approach-retreat-approach-v1',reason='Sustained approach after retreat and departure from striker region; inferred image-space interval only; no verified release, contact or bounce')

# Teammate CricketVisionAI v2.0-rc2/work/application/pitch_geometry.py
def propose_landmarks(frame, box):

    x1, y1, x2, y2 = map(float, box)

    w = x2 - x1
    h = y2 - y1

    if w < 100 or h < 120:
        return None

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    )

    hsv = cv2.cvtColor(
        frame, cv2.COLOR_BGR2HSV
    )

    top = cv2.morphologyEx(
        gray,
        cv2.MORPH_TOPHAT,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (11, 11)
        )
    )

    mask = np.uint8(
        (top > 8)
        & (gray > 140)
        & (hsv[:, :, 1] < 100)
    ) * 255

    lines = cv2.HoughLinesP(
        mask,
        1,
        np.pi / 180,
        12,
        minLineLength=10,
        maxLineGap=4
    )

    if lines is None:
        return None

    pools = {
        k: [] for k in [
            "fl", "fr", "nl", "nr"
        ]
    }

    for x, y, X, Y in lines[:, 0]:

        if y > Y:
            x, y, X, Y = X, Y, x, y

        dy = Y - y

        if (
            dy < 10
            or dy > 0.25 * h
            or abs(X - x) > 0.45 * dy
        ):
            continue

        mid = (x + X) / 2

        for side, edge in [
            ("l", x1),
            ("r", x2)
        ]:

            if abs(mid - edge) > 0.12 * w:
                continue

            if (
                y1 - 0.08*h <= y
                and Y <= y1 + 0.32*h
            ):

                pools["f" + side].append(
                    (float(X), float(Y), dy)
                )

            if (
                y >= y2 - 0.22*h
                and Y <= y2 + 0.05*h
                and y <= y2 - 4
            ):

                pools["n" + side].append(
                    (float(x), float(y), dy)
                )

    def pairs(a, b):

        result = []

        for L in pools[a]:

            for R in pools[b]:

                if abs(
                    L[1] - R[1]
                ) > max(5, 0.025*h):

                    continue

                if not (
                    0.65*w
                    <= R[0] - L[0]
                    <= 1.25*w
                ):
                    continue

                score = (
                    L[2] + R[2]
                    - 2*abs(L[1] - R[1])
                )

                result.append(
                    (score, L, R)
                )

        return sorted(
            result, reverse=True
        )[:20]

    options = []

    for sf, fl, fr in pairs("fl", "fr"):

        for sn, nl, nr in pairs("nl", "nr"):

            fw = fr[0] - fl[0]
            nw = nr[0] - nl[0]

            gap = (
                nl[1] + nr[1]
                - fl[1] - fr[1]
            ) / 2

            if gap < 0.5*h:
                continue

            if not 1.05 <= nw/fw <= 2.5:
                continue

            if (
                nl[0] > fl[0] + 0.06*w
                or nr[0] < fr[0] - 0.06*w
            ):
                continue

            pts = np.float32([
                fl[:2],
                fr[:2],
                nr[:2],
                nl[:2]
            ])

            if not cv2.isContourConvex(pts):
                continue

            options.append(
                (sf + sn, pts)
            )

    if not options:
        return None

    options.sort(
        key=lambda q: q[0],
        reverse=True
    )

    best = options[0][1]

    # Reject materially different,
    # similarly scored proposals.

    for score, pts in options[1:]:

        if score < options[0][0]*0.90:
            break

        difference = np.max(
            np.linalg.norm(
                pts - best,
                axis=1
            )
        )

        if difference > max(10, 0.04*w):
            return None

    return best



def direct_bridge(frames, old, new, w, h):
    # Re-estimate directly between real frames; never compose across a failed step.
    rw=min(w,640); rh=round(h*rw/w)
    S=np.diag([rw/w,rh/h,1.]); inv=np.linalg.inv(S)
    def gray(f):return cv2.cvtColor(cv2.resize(frames[f],(rw,rh)),cv2.COLOR_BGR2GRAY)
    M=step_alignment(gray(old),gray(new))
    return None if M is None else inv@M@S

def recover_role(old,last,local,people,align,frames,w,h,fps):
    if old is None or last is None or local-last>max(2,round(fps*.35)):return None,'unavailable'
    A=np.eye(3)
    for t in range(last+1,local+1):
        if align.get(t) is None:
            A=None;break
        A=align[t]@A
    method='adjacent_chain'
    if A is None:
        A=direct_bridge(frames,last,local,w,h);method='direct_bridge'
    if A is None:return None,'alignment_failed'
    p=associate(old,people,A)
    return p,method if p is not None else 'association_ambiguous'

def transform_between(old,new,align,frames,w,h):
    """Use validated adjacent chain, otherwise a validated direct transformation.
    Invert a validated forward transform for backward association; never bridge
    a missing transformation by pretending it is identity.
    """
    if old==new:return np.eye(3)
    a,b=sorted((old,new)); A=np.eye(3)
    for k in range(a+1,b+1):
        M=align.get(k)
        if M is None:
            A=direct_bridge(frames,a,b,w,h)
            break
        A=M@A
    if A is None:return None
    return A if old<new else np.linalg.inv(A)


def fill_role_gaps(roles,people_by_frame,align,frames,w,h,fps,start):
    """Only fill missing interior role observations when BOTH existing real
    anchors independently select the same detection. Do not overwrite an
    existing assignment, extrapolate past the last anchor, or create a wrist.
    Camera gaps remain gaps for flight segmentation.
    """
    original={f:tuple(v) for f,v in roles.items()}
    result={f:list(v) for f,v in original.items()}
    recovered=[[],[]]; limit=max(2,round(fps*.4))
    for ri in (0,1):
        anchors=sorted(f for f,v in original.items() if v[ri] is not None)
        for f in sorted(original):
            if original[f][ri] is not None:continue
            left=[k for k in anchors if 0<f-k<=limit];right=[k for k in anchors if 0<k-f<=limit]
            if not left or not right:continue
            a,b=left[-1],right[0]
            A=transform_between(a-start,f-start,align,frames,w,h)
            B=transform_between(b-start,f-start,align,frames,w,h)
            if A is None or B is None:continue
            people=people_by_frame[f]
            p=associate(original[a][ri],people,A);q=associate(original[b][ri],people,B)
            if p is not None and p is q and p is not result[f][1-ri]:
                result[f][ri]=p;recovered[ri].append(f)
    return {f:tuple(v) for f,v in result.items()},recovered


def coverage_diagnostics(rows, info, e, fps, decision):
    last=rows[-1]['frame'];first=rows[0]['frame'];start=round(float(e['start'])*fps)
    end=start+int(e['frames'])-1
    independent=[r for r in rows if not r['near_repeat']]
    with_striker=[r for r in independent if r.get('batter_distance') is not None]
    closest=min(with_striker,key=lambda r:r['batter_distance']) if with_striker else None
    return dict(clip_first_frame=start,clip_last_frame=end,first_observation=first,last_observation=last,
                frames_after_last_observation=end-last,independent_observations=len(independent),
                independent_striker_observations=len(with_striker),
                closest_observed_striker_frame=closest['frame'] if closest else None,
                closest_observed_striker_distance=closest['batter_distance'] if closest else None,
                independent_observations_after_closest=sum(r['frame']>closest['frame'] for r in with_striker) if closest else None,
                missing_departure_evidence=None if closest is None else bool(decision['status']=='abstain' and sum(r['frame']>closest['frame'] for r in with_striker)<2),
                interpretation='Coverage of retained observations only; missing observations do not prove no ball or bat contact.')


def infer_direct_pattern(rows,fps):
    # Alternative for ordinary approaches, requiring observed wrist proximity,
    # sustained separation and observed departure. Missing endpoint is not success.
    rr=[r for r in rows if not r['near_repeat']]
    if len(rr)<7 or any(r.get('batter_distance') is None for r in rr):return []
    ds=np.array([r['batter_distance'] for r in rr],float)
    if not np.isfinite(ds).all():return []
    options=[]
    for i in range(1,len(rr)-4):
        prev=rr[i-1].get('bowler_wrist'); cur=rr[i].get('bowler_wrist')
        if prev is None or cur is None or prev>.38 or cur<.45 or cur-prev<.12:continue
        if ds[i]<.45:continue
        for j in range(i+2,len(rr)-2):
            if rr[j]['frame']-rr[i]['frame']>round(1.7*fps):break
            if ds[j]>.18 or ds[i]-ds[j]<.30 or ds[j]>ds[j-1] or ds[j]>ds[j+1]:continue
            if np.mean(np.diff(ds[i:j+1])<=.025)<.8:continue
            k=j
            while k+1<len(rr) and ds[k+1]<=ds[j]+.03:k+=1
            if k+2>=len(rr):continue
            end=min(len(rr)-1,k+max(3,round(.4*fps)))
            if ds[end]-ds[j]<.15 or np.mean(np.diff(ds[k:end+1])>=-.025)<.8:continue
            options.append(dict(start=rr[i]['frame'],end=rr[k]['frame'],closest_frame=rr[j]['frame'],minimum_distance=float(ds[j]),method='direct-approach-v1',reason='Observed wrist separation, sustained approach and departure; image-space interval only'))
    return options

def infer_boundaries(rows,fps):
    # Break at missing striker evidence and failed camera steps: recovery is for
    # subsequent observations only, not retroactive evidence across the gap.
    blocks=[]; block=[]; gap=max(2,round(fps*.15))
    for r in rows:
        if r.get('batter_distance') is None or r.get('camera_step_ok') is False or (block and r['frame']-block[-1]['frame']>gap):
            if block:blocks.append(block)
            block=[]
        if r.get('batter_distance') is not None:block.append(r)
    if block:blocks.append(block)
    hypotheses=[]; diagnostics=[]
    for block in blocks:
        old=infer_retreat_pattern(block,fps)
        diagnostics.append(dict(start=block[0]['frame'],end=block[-1]['frame'],observations=len(block),retreat_status=old['status'],retreat_reason=old['reason']))
        if old['status']=='provisional':hypotheses.append(old)
        elif old.get('interval_candidates'):
            hypotheses.extend(dict(x,method='approach-retreat-approach-v1') for x in old['interval_candidates'])
        hypotheses.extend(infer_direct_pattern(block,fps))
    unique={(x['start'],x['end']):x for x in hypotheses}
    if len(unique)!=1:return dict(status='abstain',reason='No unique complete interval with release/approach and departure evidence in a continuous block',method='multi-hypothesis-v1',interval_candidates=list(unique.values()),continuous_blocks=diagnostics)
    return dict(next(iter(unique.values())),status='provisional',continuous_blocks=diagnostics)

def decode(video,first,last,info):
    cap=cv2.VideoCapture(str(video));frames={};align={};repeat={};prev=None
    try:
        if not cap.isOpened():raise ValueError('Cannot open original.mp4')
        w,h=int(info['width']),int(info['height']);rw=min(w,640);rh=round(h*rw/w);S=np.diag([rw/w,rh/h,1.]);inv=np.linalg.inv(S)
        for f in range(last+1):
            ok,im=cap.read()
            if not ok or im.shape[:2]!=(h,w):raise ValueError(f'Cannot read expected frame {f}')
            if f<first:continue
            g=cv2.cvtColor(cv2.resize(im,(rw,rh)),cv2.COLOR_BGR2GRAY)
            if prev is not None:
                M=step_alignment(prev,g);align[f]=None if M is None else inv@M@S
                repeat[f]=bool(np.mean(cv2.absdiff(prev,g))<.65)
            else:repeat[f]=False
            frames[f]=im;prev=g
    finally:cap.release()
    return frames,align,repeat

def audit_full_clip(video,info,e,model_path,retained_ids,out):
    """Fresh native-frame detections, not associated ball tracks or ground truth."""
    from ultralytics import YOLO
    model=YOLO(str(model_path))
    if model.task!='detect':raise ValueError('Use the trained ball bounding-box detector')
    fps=float(info['fps']);start=round(float(e['start'])*fps);n=int(e['frames'])
    if not 0<n<=480:raise ValueError('Full-clip audit limited to 480 frames')
    cap=cv2.VideoCapture(str(video));counts=[];boxes=[];retained=set(retained_ids);last=max(retained)
    try:
        if not cap.isOpened():raise ValueError('Cannot open clip for fresh ball audit')
        for i in range(n):
            ok,im=cap.read()
            if not ok or im.shape[:2]!=(int(info['height']),int(info['width'])):raise ValueError(f'Cannot read audit frame {i}')
            f=start+i;result=model.predict(im,imgsz=960,conf=.15,device='cpu',verbose=False)[0]
            b=result.boxes;count=0 if b is None else len(b)
            counts.append(dict(frame=f,retained=f in retained,after_last_retained=f>last,raw_candidates=count))
            if count:
                for rect,conf,cls in zip(b.xyxy.cpu().numpy(),b.conf.cpu().numpy(),b.cls.cpu().numpy()):
                    x1,y1,x2,y2=map(float,rect)
                    boxes.append(dict(frame=f,x=(x1+x2)/2,y=(y1+y2)/2,x1=x1,y1=y1,x2=x2,y2=y2,confidence=float(conf),class_id=int(cls)))
            if (i+1)%20==0 or i+1==n:print(f'Native ball audit: {i+1}/{n} frames',flush=True)
    finally:cap.release()
    save_rows(out/'native_ball_counts.csv',counts,list(counts[0]))
    save_rows(out/'native_ball_candidates.csv',boxes,['frame','x','y','x1','y1','x2','y2','confidence','class_id'])
    return dict(frames_tested=n,frames_with_raw_candidates=sum(r['raw_candidates']>0 for r in counts),
                post_track_frames=sum(r['after_last_retained'] for r in counts),
                post_track_frames_with_raw_candidates=sum(r['after_last_retained'] and r['raw_candidates']>0 for r in counts),
                post_track_candidate_frames=[r['frame'] for r in counts if r['after_last_retained'] and r['raw_candidates']>0],
                settings={'imgsz':960,'conf':.15,'device':'cpu'},interpretation='Unassociated detection candidates; do not establish actual ball, bounce, or contact.')


def run(root,out,model_path,ref,reference_only,pitch_path=None,ball_path=None):
    d=json.loads((root/'summary.json').read_text(encoding='utf-8-sig'));info=d['video'];fps=float(info['fps']);w,h=int(info['width']),int(info['height'])
    if not (0<fps<=120 and w>0 and h>0):raise ValueError('Invalid source metadata')
    events=d['events'];
    if len(events)!=1:raise ValueError('Pilot expects a single Quick Analysis delivery')
    e=events[0];ev=e['event'];base=root/ev;start=round(float(e['start'])*fps)
    points=load_rows(base/'points.csv');candidates=load_rows(base/'bounce_candidates.csv');points.sort(key=lambda p:int(p['frame']))
    if not points:raise ValueError('No retained observations')
    ids=[int(p['frame']) for p in points]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate frame IDs')
    if not all(start<=i<start+int(e['frames']) for i in ids):raise ValueError('Observation outside clip')
    if not all(0<=float(p['x'])<w and 0<=float(p['y'])<h and math.isfinite(float(p['confidence'])) for p in points):raise ValueError('Invalid observations')
    first,last=ids[0]-start,ids[-1]-start
    if last-first+1>180:raise ValueError('Pilot limits retained span to 180 frames')
    frames,align,repeat=decode(base/'original.mp4',first,last,info)
    print(f'Dataset: {d["id"]} | {ev} | {len(points)} original observations')
    print(f'Camera steps accepted: {sum(v is not None for v in align.values())}/{len(align)}; failed at source frames {[k+start for k,v in align.items() if v is None]}')
    print(f'Near-repeat image frames: {sum(repeat.values())}')
    rows=[]; roles={}; people_by_frame={}; model=None
    if not reference_only:
        from ultralytics import YOLO
        model=YOLO(str(model_path))
        if model.task!='pose' or list(getattr(model.model,'yaml',{}).get('kpt_shape',[]))!=[17,3]:raise ValueError('Use a COCO 17-keypoint human pose model, not cricket pitch pose weights')
        print('Human pose model loaded (17 keypoints). CPU inference; no training.')
    pitch_model=None; pitch_results=[]
    if pitch_path and not reference_only:
        from ultralytics import YOLO
        pitch_model=YOLO(str(pitch_path))
        if pitch_model.task!='detect':raise ValueError('Use the pitch bounding-box detection model')
    oldb=olds=None; oldbf=oldsf=None; seeded=False
    for p in points:
        f=int(p['frame']);local=f-start;xy=(float(p['x']),float(p['y']));b=s=None;people=[];b_method=s_method='not_seeded'
        if model is not None:
            result=model.predict(frames[local],imgsz=1280,conf=.30,device='cpu',verbose=False)[0]
            if result.boxes is not None and result.keypoints is not None and result.keypoints.conf is not None:
                boxes=result.boxes.xyxy.cpu().numpy(); kp=result.keypoints.data.cpu().numpy(); conf=result.boxes.conf.cpu().numpy()
                for box,k,c in zip(boxes,kp,conf):
                    if k.shape==(17,3) and np.isfinite(k).all() and box[3]-box[1]>=25:people.append({'box':box,'kp':k,'conf':float(c)})
            if not seeded and f-ids[0]<=max(3,round(fps*.35)):
                b,s=seed_roles(xy,people,w,h);seeded=b is not None and s is not None
                if seeded:b_method=s_method='seed'
            elif seeded:
                b,b_method=recover_role(oldb,oldbf,local,people,align,frames,w,h,fps)
                s,s_method=recover_role(olds,oldsf,local,people,align,frames,w,h,fps)
                if b is s and b is not None:b=s=None
            # Persist last real association across brief occlusion. Never use its
            # stale wrist as a current observation; never reseed a different player.
            if seeded:
                if b is not None:oldb,oldbf=b,local
                if s is not None:olds,oldsf=s,local
        roles[f]=(b,s)
        people_by_frame[f]=people
        # Geometry is independently proposed, not used to publish metres or assign identity.
        if pitch_model is not None:
            pr=pitch_model.predict(frames[local],imgsz=640,conf=.25,device='cpu',verbose=False)[0]
            boxes=pr.boxes
            geom=None; box_conf=None
            if boxes is not None and len(boxes):
                confidences=boxes.conf.cpu().numpy(); idx=int(np.argmax(confidences)); box_conf=float(confidences[idx])
                geom=propose_landmarks(frames[local],boxes.xyxy.cpu().numpy()[idx])
            pitch_results.append(dict(frame=f,pitch_box_confidence=box_conf,landmark_proposal=None if geom is None else geom.tolist(),status='no_proposal' if geom is None else 'unverified_crease_proposal'))
        row=dict(p);row.update(frame=f,near_repeat=repeat[local],camera_step_ok=None if local==first else align.get(local) is not None,bowler_wrist=wrist_dist(xy,b) if b else None,batter_distance=distance(xy,s) if s else None,bowler_visible=b is not None,batter_visible=s is not None,people=len(people),bowler_association_method=b_method,striker_association_method=s_method);rows.append(row)
        if model is not None:print(f'Frame {f}: people={len(people)} bowler={b is not None} striker={s is not None}')
    recovered=[[],[]]
    if model is not None:
        roles,recovered=fill_role_gaps(roles,people_by_frame,align,frames,w,h,fps,start)
        for r in rows:
            f=r['frame'];b,s=roles[f];xy=(float(r['x']),float(r['y']))
            if f in recovered[0]:r.update(bowler_wrist=wrist_dist(xy,b),bowler_visible=True,bowler_association_method='two_sided_bridge')
            if f in recovered[1]:r.update(batter_distance=distance(xy,s),batter_visible=True,striker_association_method='two_sided_bridge')
    decision={'status':'not_run','reason':'Reference-only test; automatic human pose inference disabled'} if reference_only else infer_boundaries(rows,fps)
    ref_range=tuple(ref) if ref else None
    if ref_range and not(ids[0]<=ref_range[0]<=ref_range[1]<=ids[-1]):raise ValueError('Reference bounds outside retained observation range')
    auto_range=(decision['start'],decision['end']) if decision['status']=='provisional' else None
    for r in rows:
        f=r['frame'];r['reference_keep']=None if ref_range is None else ref_range[0]<=f<=ref_range[1];r['automatic_keep']=None if auto_range is None else auto_range[0]<=f<=auto_range[1]
    def audit(c,bounds):
        if bounds is None:return 'not_evaluated'
        try:a,b,f=(int(c[k]) for k in ('before_frame','after_frame','candidate_frame'))
        except (KeyError,ValueError):return 'missing_support'
        return 'inside_window_not_verified' if bounds[0]<=a<f<b<=bounds[1] else 'outside_window_or_support'
    for c in candidates:c['reference_audit']=audit(c,ref_range);c['automatic_audit']=audit(c,auto_range)
    out.mkdir(parents=True,exist_ok=False)
    save_rows(out/'phase_observations.csv',rows,list(rows[0]))
    save_rows(out/'candidate_audit.csv',candidates,list(candidates[0]) if candidates else ['candidate_frame','reference_audit','automatic_audit'])
    if auto_range:save_rows(out/'provisional_flight.csv',[r for r in rows if r['automatic_keep']],list(rows[0]))
    if ref_range:save_rows(out/'reference_flight.csv',[r for r in rows if r['reference_keep']],list(rows[0]))
    report=dict(dataset=d['id'],event=ev,observations=len(rows),camera_steps=len(align),camera_accepted=sum(v is not None for v in align.values()),camera_failed_frames=[k+start for k,v in align.items() if v is None],near_repeat_frames=[k+start for k,v in repeat.items() if v],automatic=decision,reference_range=ref_range,reference_count=sum(r['reference_keep'] is True for r in rows) if ref_range else None,automatic_count=sum(r['automatic_keep'] is True for r in rows) if auto_range else None,original_candidates=len(candidates),reference_candidates_inside=sum(c['reference_audit']=='inside_window_not_verified' for c in candidates) if ref_range else None,publication='none; original results unchanged; no metric coordinates or new bounce candidates',direct_bridge_bowler_frames=[r['frame'] for r in rows if r['bowler_visible'] and r['bowler_association_method']=='direct_bridge'],direct_bridge_striker_frames=[r['frame'] for r in rows if r['batter_visible'] and r['striker_association_method']=='direct_bridge'])
    report['two_sided_bowler_frames']=recovered[0]
    report['two_sided_striker_frames']=recovered[1]
    report['final_role_counts']={'bowler':sum(r['bowler_visible'] for r in rows),'striker':sum(r['batter_visible'] for r in rows)}
    report['coverage']=coverage_diagnostics(rows,info,e,fps,decision)
    if auto_range and ref_range:report['reference_boundary_errors_frames']=[auto_range[0]-ref_range[0],auto_range[1]-ref_range[1]]
    if pitch_model is not None:
        (out/'pitch_geometry_diagnostics.json').write_text(json.dumps(pitch_results,indent=2),encoding='utf-8')
        report['pitch_geometry_proposals']=sum(x['landmark_proposal'] is not None for x in pitch_results)
    if ball_path and not reference_only:
        try:report['native_ball_audit']=audit_full_clip(base/'original.mp4',info,e,ball_path,ids,out)
        except Exception as exc:report['native_ball_audit']={'status':'error','reason':str(exc)}
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    # Original frame crops with retained raw marker and role boxes (not a transformed trajectory).
    selected=rows[::max(1,math.ceil(len(rows)/24))];tiles=[]
    for r in selected:
        f=r['frame'];im=frames[f-start].copy();b,s=roles[f]
        for person,label,color in [(b,'Bowler',(0,210,255)),(s,'Striker',(255,220,0))]:
            if person is not None:
                a,c,j,k=map(int,person['box']);cv2.rectangle(im,(a,c),(j,k),color,2);cv2.putText(im,label,(a,max(15,c-5)),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
        color=(0,200,70) if r['automatic_keep'] else (0,180,255) if r['reference_keep'] else (200,200,200)
        cv2.circle(im,(round(float(r['x'])),round(float(r['y']))),10,color,2)
        tile=cv2.resize(im,(384,216));tile=cv2.copyMakeBorder(tile,0,30,0,0,cv2.BORDER_CONSTANT,value=(22,22,22));cv2.putText(tile,f'F{f} | auto: {r["automatic_keep"]} | ref: {r["reference_keep"]}',(8,237),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1);tiles.append(tile)
    while len(tiles)%4:tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out/'phase_preview.jpg'),np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
    print(json.dumps(report,indent=2));print('Output:',out)

def replay_diagnostics(folder,out,ref):
    report=json.loads((folder/'report.json').read_text(encoding='utf-8-sig'))
    rows=load_rows(folder/'phase_observations.csv')
    if not rows:raise ValueError('No observations')
    def flag(v):
        if v=='True':return True
        if v=='False':return False
        if v=='':return None
        raise ValueError('Invalid flag')
    for r in rows:
        r['frame']=int(r['frame']);r['time']=float(r['time'])
        for k in ('near_repeat','camera_step_ok','bowler_visible','batter_visible'):r[k]=flag(r[k])
        for k in ('bowler_wrist','batter_distance'):r[k]=float(r[k]) if r[k] else None
    if any(b['frame']<=a['frame'] or b['time']<=a['time'] for a,b in zip(rows,rows[1:])):raise ValueError('Nonmonotonic observations')
    fps=(rows[-1]['frame']-rows[0]['frame'])/(rows[-1]['time']-rows[0]['time'])
    if not 0<fps<=120:raise ValueError('Invalid inferred FPS')
    decision=infer_boundaries(rows,fps)
    bounds=(decision['start'],decision['end']) if decision['status']=='provisional' else None
    for r in rows:r['automatic_keep']=None if bounds is None else bounds[0]<=r['frame']<=bounds[1]
    out.mkdir(parents=True,exist_ok=False)
    save_rows(out/'phase_observations.csv',rows,list(rows[0]))
    if bounds:save_rows(out/'provisional_flight.csv',[r for r in rows if r['automatic_keep']],list(rows[0]))
    audit=load_rows(folder/'candidate_audit.csv')
    for c in audit:
        try:a,b,f=(int(c[k]) for k in ('before_frame','after_frame','candidate_frame'))
        except (KeyError,ValueError):c['v31_audit']='missing_support';continue
        c['v31_audit']='not_evaluated' if bounds is None else 'inside_window_not_verified' if bounds[0]<=a<f<b<=bounds[1] else 'outside_window_or_support'
    save_rows(out/'candidate_audit.csv',audit,list(audit[0]) if audit else ['candidate_frame','v31_audit'])
    result=dict(dataset=report['dataset'],event=report['event'],mode='cached diagnostic replay; no new pose inference or two-sided association',fps=fps,automatic=decision,automatic_count=sum(r['automatic_keep'] is True for r in rows) if bounds else None,reference_range=ref,publication='none; experimental interval only')
    if bounds and ref:result['reference_boundary_errors_frames']=[bounds[0]-ref[0],bounds[1]-ref[1]]
    (out/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));print('Output:',out)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset');p.add_argument('--diagnostics',type=Path);p.add_argument('--zip',type=Path);p.add_argument('--pose-model',default='yolov8n-pose.pt');p.add_argument('--pitch-model',type=Path);p.add_argument('--ball-model',type=Path);p.add_argument('--reference',type=int,nargs=2);p.add_argument('--reference-only',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    if sum(map(bool,(a.dataset,a.zip,a.diagnostics)))!=1:p.error('Specify exactly one of --dataset, --zip or --diagnostics')
    if a.reference_only and not a.reference:p.error('--reference-only requires --reference START END')
    if a.dataset and (not a.dataset.replace('_','').replace('-','').isalnum()):p.error('Invalid dataset ID')
    out=a.out or Path('data/tfis_v33_pilot')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if a.diagnostics:
        replay_diagnostics(a.diagnostics,out,a.reference);return
    if a.zip:
        with tempfile.TemporaryDirectory() as temp:
            with zipfile.ZipFile(a.zip) as z:
                for n in z.namelist():
                    q=(Path(temp)/n).resolve()
                    if not q.is_relative_to(Path(temp).resolve()):raise ValueError('Unsafe ZIP path')
                z.extractall(temp)
            run(Path(temp),out,a.pose_model,a.reference,a.reference_only,a.pitch_model,a.ball_model)
    else:run(Path('data/results')/a.dataset,out,a.pose_model,a.reference,a.reference_only,a.pitch_model,a.ball_model)
if __name__=='__main__':main()

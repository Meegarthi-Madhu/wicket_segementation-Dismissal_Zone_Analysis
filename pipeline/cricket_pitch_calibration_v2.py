"""Manual, same-frame point/line pitch-plane calibration. No physical ground-truth claim."""
import numpy as np
import cv2

LENGTH=20.1168
WIDTH=3.048
OFFSET=1.2192
RETURN=1.3208
POINTS={'P1':(-RETURN,OFFSET),'P2':(RETURN,OFFSET),
        'P3':(-RETURN,LENGTH-OFFSET),'P4':(RETURN,LENGTH-OFFSET),
        'P5':(0.,0.),'P6':(0.,LENGTH)}
# l=[a,b,c] in metres; l dot [X,Y,1]=0.
LINES={'striker_popping':(0.,1.,-OFFSET),'bowler_popping':(0.,1.,-(LENGTH-OFFSET)),
       'left_return':(1.,0.,RETURN),'right_return':(1.,0.,-RETURN),
       'striker_bowling':(0.,1.,0.),'bowler_bowling':(0.,1.,-LENGTH)}

def _project(H,xy):
    p=np.column_stack([np.asarray(xy,dtype=float).reshape(-1,2),np.ones(len(np.asarray(xy).reshape(-1,2)))])
    q=p@H.T
    if np.any(np.abs(q[:,2])<1e-10): raise ValueError('Projection near horizon')
    out=q[:,:2]/q[:,2:3]
    if not np.isfinite(out).all(): raise ValueError('Nonfinite projection')
    return out

def _groups(points,lines,width,height):
    def valid(p):
        p=np.asarray(p,float)
        if p.shape!=(2,) or not np.isfinite(p).all() or not (0<=p[0]<width and 0<=p[1]<height):
            raise ValueError('Point outside image or invalid')
        # Existing scoreboard exclusion, never use overlay as a physical landmark.
        if p[1]>=0.84*height: raise ValueError('Calibration point in excluded lower 16% scoreboard region')
        return p
    out=[]
    for name,p in points.items():
        if name not in POINTS or p is None: continue
        out.append((name,'point',np.asarray([valid(p)]),np.asarray(POINTS[name],float)))
    for name,p in lines.items():
        if name not in LINES or p is None or len(p)!=2: continue
        xy=np.asarray([valid(q) for q in p])
        if np.linalg.norm(xy[0]-xy[1])<15: raise ValueError(f'{name}: mark a segment at least 15 pixels long')
        out.append((name,'line',xy,np.asarray(LINES[name],float)))
    return out

def _fit(groups,width,height):
    # Fixed conditioning transforms; normalized image and pitch coordinates.
    Ti=np.array([[1/width,0,-.5],[0,1/height,-.5],[0,0,1.]])
    Tw=np.array([[1/RETURN,0,0],[0,2/LENGTH,-1],[0,0,1.]])
    rows=[]
    for _,kind,xy,target in groups:
        p=(Ti@np.column_stack([xy,np.ones(len(xy))]).T).T
        if kind=='point':
            u,v,_=Tw@np.r_[target,1.]
            q=p[0]
            rows.extend([np.r_[q,np.zeros(3),-u*q],np.r_[np.zeros(3),q,-v*q]])
        else:
            l=np.linalg.inv(Tw).T@target
            l=l/np.linalg.norm(l)
            rows.extend([np.outer(l,q).ravel() for q in p])
    A=np.asarray(rows,float)
    if len(rows)<8: raise ValueError('Fewer than eight scalar geometric constraints')
    _,s,vt=np.linalg.svd(A,full_matrices=True)
    # Need 8 independent constraints, not just 8 rows. Conditioning threshold is heuristic.
    if len(s)<8 or s[7]/s[0]<1e-4: raise ValueError('Insufficient independent constraints / unstable geometry')
    H=np.linalg.inv(Tw)@vt[-1].reshape(3,3)@Ti
    if np.linalg.matrix_rank(H)<3 or not np.isfinite(H).all(): raise ValueError('Singular homography')
    H=H/np.linalg.norm(H)
    # Known pitch corners must project to a nondegenerate convex quadrilateral.
    corners=[POINTS[k] for k in ['P1','P2','P4','P3']]
    inv=np.linalg.inv(H)
    # Reject mapping through a projective horizon within the canonical pitch rectangle.
    denom=np.column_stack([corners,np.ones(4)])@inv[2]
    if not (np.all(denom>0) or np.all(denom<0)): raise ValueError('Pitch crosses projective horizon')
    poly=_project(inv,corners).astype(np.float32)
    if not cv2.isContourConvex(poly) or abs(cv2.contourArea(poly))<1000: raise ValueError('Invalid projected pitch geometry')
    # In normal behind-bowler view striker appears above bowler, left is screen-left.
    if not (poly[0,0]<poly[1,0] and poly[3,0]<poly[2,0] and np.mean(poly[:2,1])<np.mean(poly[2:,1])):
        raise ValueError('Geometry inconsistent with standard behind-bowler orientation')
    return H

def _errors(H,g):
    _,kind,xy,target=g
    q=_project(H,xy)
    if kind=='point': return float(np.linalg.norm(q[0]-target))
    return float(np.max(np.abs(q@target[:2]+target[2])/np.linalg.norm(target[:2])))

def calibrate(record,width=1280,height=720):
    """Returns status, provisional position, consistency checks; never fills unresolved positions."""
    r={'event_id':record['event_id'],'frame_index':int(record['frame_index']),
       'lateral_m':None,'distance_from_striker_m':None,'max_fit_residual_m':None,
       'max_holdout_residual_m':None,'holdout_groups':0,'constraints':0,
       'contact_assessment':record.get('contact','unreviewed'),'physical_contact_verified':False,
       'automatic_mapping':False,'status':'Unresolved','reason':''}
    try:
        if not record.get('reviewed',False): raise ValueError('Frame not reviewed')
        if record.get('contact') not in ('apparent','uncertain'): raise ValueError('No visually supported bounce candidate')
        ball=np.asarray(record.get('ball'),float)
        if ball.shape!=(2,) or not np.isfinite(ball).all() or not(0<=ball[0]<width and 0<=ball[1]<.84*height): raise ValueError('Missing/occluded bounce position')
        groups=_groups(record.get('points',{}),record.get('lines',{}),width,height)
        r['constraints']=len(groups)*2
        H=_fit(groups,width,height)
        # Restrict ball to convex hull of genuinely annotated image support, not extrapolated corners.
        hull=cv2.convexHull(np.concatenate([g[2] for g in groups]).astype(np.float32))
        if cv2.contourArea(hull)<1000 or cv2.pointPolygonTest(hull,tuple(ball),False)<0:
            raise ValueError('Ball outside annotated support hull / support too small')
        q=_project(H,[ball])[0]
        r['max_fit_residual_m']=max(_errors(H,g) for g in groups)
        if r['max_fit_residual_m']>0.5: raise ValueError('Inconsistent calibration annotations (>0.5 m fit residual)')
        holds=[]
        for i,g in enumerate(groups):
            try: holds.append(_errors(_fit(groups[:i]+groups[i+1:],width,height),g))
            except (ValueError,np.linalg.LinAlgError,cv2.error): pass
        r['holdout_groups']=len(holds)
        if holds:
            r['max_holdout_residual_m']=max(holds)
            if max(holds)>0.5: raise ValueError('Leave-one-landmark-group-out consistency failed (>0.5 m)')
        if not (-WIDTH/2<=q[0]<=WIDTH/2 and 0<=q[1]<=LENGTH): raise ValueError('Candidate projects outside nominal pitch')
        r.update(lateral_m=float(q[0]),distance_from_striker_m=float(q[1]),status='Provisional',
                 reason='Manual-assisted; '+('redundant constraints consistent' if holds else 'no redundant constraint check')+'; physical contact unverified',homography=H.tolist())
    except (ValueError,np.linalg.LinAlgError,cv2.error) as e:
        r['reason']=str(e)
    return r

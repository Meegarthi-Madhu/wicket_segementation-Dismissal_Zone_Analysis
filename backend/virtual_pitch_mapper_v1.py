"""Read-only virtual-pitch camera-template pilot. OpenCV and NumPy only.
A previously calibrated match reference bank supplies metric pitch geometry.
Ground-surface templates locate approximate zoom/translation; independent visible
crease-end patches refine it. All outputs are conditional, never selected bounces.
"""
import argparse,csv,json,zipfile,hashlib
from datetime import datetime
from pathlib import Path
import cv2,numpy as np
WORLD=np.float32([[-1.32,1.22],[1.32,1.22],[1.32,18.90],[-1.32,18.90]])

def project(p,H):return cv2.perspectiveTransform(np.float32(p).reshape(-1,1,2),H).reshape(-1,2)
def similarity(a,b):
    z=complex(*(a[1]-a[0]));c=complex(*(b[1]-b[0]))/z;t=complex(*b[0])-c*complex(*a[0]);return np.array([[c.real,-c.imag,t.real],[c.imag,c.real,t.imag],[0,0,1.]])
def metric(q,p):return project([p],cv2.getPerspectiveTransform(np.float32(q),WORLD))[0]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_audit(p):
    if p.suffix.lower()=='.zip':
        with zipfile.ZipFile(p) as z:
            names=[n for n in z.namelist() if n.replace('\\','/').split('/')[-1]=='report.json']
            if len(names)!=1:raise ValueError('Expected exactly one report.json in audit ZIP')
            return json.loads(z.read(names[0]))
    return json.loads(p.read_text(encoding='utf-8-sig'))
def color(im):
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(np.float32);a=lab[:,:,1]-128
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);valid=(hsv[:,:,0]<45)&(hsv[:,:,0]>7)&(hsv[:,:,1]>45)&(hsv[:,:,2]>50)
    a=np.clip(a,-4,24);a[~valid]=4
    return cv2.GaussianBlur(a,(5,5),0),valid

def contrast(im):
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)/255;return g-cv2.GaussianBlur(g,(0,0),5)
def surface_template(im,p):
    h,w=im.shape[:2];width=np.linalg.norm(p[1]-p[0]);mid=p[:2].mean(0);ang=np.arctan2(*(p[1]-p[0])[::-1]);c,s=np.cos(ang),np.sin(ang)
    X,Y=np.meshgrid(np.arange(-95,96)/100,np.arange(-40,41)/100);mx=(mid[0]+width*(X*c-Y*s)).astype('float32');my=(mid[1]+width*(X*s+Y*c)).astype('float32');a,v=color(im);t=cv2.remap(a,mx,my,cv2.INTER_LINEAR);mask=cv2.remap(v.astype('uint8'),mx,my,cv2.INTER_NEAREST);mask[(abs(X)<.2)&(Y<.15)]=0;mask[(Y>.15)&(abs(X)<.27)]=0;mask[(mx<0)|(mx>=w)|(my<0)|(my>=.85*h)]=0
    if mask.mean()<.40:raise ValueError('Insufficient reference surface visibility')
    return t,mask

def surface_match(small,template):
    # Search a bounded family of virtual views (scale + translation). At low
    # resolution the coarse search is cheap. The full-resolution crease patches
    # subsequently refine translation, scale and roll independently.
    a=small[20:155,45:275];t,m=template;best=[]
    for width in range(45,113,3):
        W=round(t.shape[1]*width/100);H=round(t.shape[0]*width/100)
        if W>a.shape[1] or H>a.shape[0]:continue
        tt=cv2.resize(t,(W,H));mm=cv2.resize(m,(W,H),interpolation=cv2.INTER_NEAREST)
        scores=cv2.matchTemplate(a,tt,cv2.TM_CCOEFF_NORMED,mask=mm);scores[~np.isfinite(scores)]=-1
        xx=np.arange(scores.shape[1])+W*.4974+45;yy=np.arange(scores.shape[0])+H*40/81+20
        scores[:,(xx<.42*320)|(xx>.58*320)]=-1;scores[(yy<.21*180)|(yy>.65*180),:]=-1
        _,v,_,pt=cv2.minMaxLoc(scores);x=(pt[0]+W*.4974+45)*4;y=(pt[1]+H*40/81+20)*4;best.append((v,x,y,width*4))
    return max(best)

def crease_refine(g,gr,q,guess,width):
    rw=np.linalg.norm(q[1]-q[0]);scale=width/rw;pts=[];scores=[]
    for i in range(2):
        x,y=q[i];a=round(.045*rw);up=round(.14*rw);down=round(.035*rw);x0=round(x)-a;y0=round(y)-up
        if x0<0 or y0<0 or round(y)+down>=gr.shape[0] or round(x)+a>=gr.shape[1]:return None,None
        template=gr[y0:round(y)+down+1,x0:round(x)+a+1];template=cv2.resize(template,None,fx=scale,fy=scale);h,w=template.shape;ox=(x-x0)*scale;oy=(y-y0)*scale
        gx,gy=guess[i];pad=round(.075*width);lx=max(0,int(gx-ox-pad));ly=max(0,int(gy-oy-pad));rx=min(g.shape[1],int(gx-ox+w+pad));ry=min(g.shape[0],int(gy-oy+h+pad));search=g[ly:ry,lx:rx]
        if search.shape[0]<h or search.shape[1]<w:return None,None
        cc=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED);_,score,_,loc=cv2.minMaxLoc(cc);pts.append([lx+loc[0]+ox,ly+loc[1]+oy]);scores.append(float(score))
    return np.array(pts),scores

def fit(im,bank,exclude):
    g=contrast(im);small=cv2.resize(color(im)[0],(320,180));attempts=[];passes=[]
    for ref in bank:
        if ref['event']==exclude:continue
        score,x,y,w=surface_match(small,ref['template']);row=dict(reference=ref['id'],reference_event=ref['event'],surface_score=float(score),coarse=[float(x),float(y),float(w)]);attempts.append(row)
        if score<.86:row['reason']='Surface template mismatch';continue
        guess=np.array([[x-w/2,y],[x+w/2,y]]);q,s=crease_refine(g,ref['contrast'],ref['q'],guess,w)
        if q is None or min(s)<.65:row['reason']='Weak independent crease appearance';row['crease_scores']=s;continue
        row['crease_scores']=s;row['crease_points']=q.tolist();delta=np.max(np.linalg.norm(q-guess,axis=1));width=np.linalg.norm(q[1]-q[0]);angle=abs(np.arctan2(*(q[1]-q[0])[::-1]))
        if delta>.08*w or not .90<=width/w<=1.10 or angle>.055:row['reason']='Crease evidence disagrees with surface fit';continue
        M=similarity(ref['q'],q);qt=project(ref['q'],M)
        if not cv2.isContourConvex(qt) or qt[2:,1].mean()<=qt[:2,1].mean():row['reason']='Invalid projected pitch';continue
        row['target_polygon']=qt.tolist();row['accepted']=True;row['quality']=float(.5*score+.5*np.mean(s));passes.append(row)
    result=dict(accepted=False,attempts=attempts,reason='Fewer than two reference frames pass independent surface and crease checks')
    if len(passes)<2:return result
    # Only retain mutually consistent estimates. If any plausible high-quality
    # fit differs materially, reject instead of silently selecting a convenient one.
    passes.sort(key=lambda r:r['quality'],reverse=True);top=passes[0];best=np.array(top['target_polygon']);width=np.linalg.norm(best[1]-best[0]);strong=[r for r in passes if r['quality']>=top['quality']-.08]
    polygons=np.array([r['target_polygon'] for r in strong]);spread=float(np.max(np.linalg.norm(polygons[:,:2]-np.median(polygons[:,:2],axis=0),axis=2)));nearspread=float(np.max(np.linalg.norm(polygons[:,2:]-np.median(polygons[:,2:],axis=0),axis=2)))
    result.update(crease_spread_px=spread,near_corner_spread_px=nearspread,support_frames=len(strong),support_deliveries=len({r['reference_event'] for r in strong}))
    if len(strong)<2 or spread>max(7,.025*width) or nearspread>max(14,.05*width):result['reason']='Reference geometry estimates disagree';return result
    q=np.median(polygons,axis=0).astype('float32');result.update(accepted=True,reason='Conditional geometry: camera similarity model, surface and crease consensus',polygon=q.tolist(),best_reference=top['reference'],surface_score=top['surface_score'],crease_scores=top['crease_scores'],offscreen_corners=int(np.sum((q[:,0]<0)|(q[:,0]>=1280)|(q[:,1]<0)|(q[:,1]>=720))))
    return result

def read_frame(root,e,n,info):
    c=cv2.VideoCapture(str(root/e['event']/'original.mp4'))
    try:
        if not c.isOpened() or int(c.get(cv2.CAP_PROP_FRAME_COUNT))!=e['frames'] or abs(c.get(cv2.CAP_PROP_FPS)-info['fps'])>.05:raise ValueError('Saved clip metadata mismatch: '+e['event'])
        if not 0<=n<e['frames']:raise ValueError('Frame index out of range')
        c.set(cv2.CAP_PROP_POS_FRAMES,n);ok,im=c.read()
        if not ok or im.shape[:2]!=(info['height'],info['width']) or abs(c.get(cv2.CAP_PROP_POS_FRAMES)-n-1)>.5:raise ValueError('Frame decode mismatch')
        return im
    finally:c.release()
def near_repeat(a,b):
    d=cv2.absdiff(a,b)[:int(.85*a.shape[0])];return float(d.mean())<=.5 and float((d.max(axis=2)>8).mean())<=.005

def point_check(root,e,b):
    with (root/e['event']/'points.csv').open(encoding='utf-8-sig',newline='') as f:rows=[r for r in csv.DictReader(f) if int(r['frame'])==b['candidate_frame']]
    if len(rows)!=1 or np.linalg.norm([float(rows[0]['x'])-b['x'],float(rows[0]['y'])-b['y']])>2:raise ValueError('Candidate differs from original trajectory point')

def build_bank(root,s,audit,out):
    events={e['event']:e for e in s['events']};info=s['video'];bank=[];baseline=[];seen=set()
    for r in audit['reports']:
        if not r.get('projection_accepted'):continue
        eid=r['event_id'];e=events[eid];b=next((b for b in e['bounce'] if b['rank']==r['original_rank'] and b['candidate_frame']==r['original_candidate_frame']),None)
        if b is None:raise ValueError('Reference audit candidate identity mismatch')
        point_check(root,e,b);baseline.append(dict(event=eid,rank=b['rank'],frame=b['candidate_frame'],conditional_lateral_m=r['conditional_lateral_m'],conditional_distance_from_far_stumps_m=r['conditional_distance_from_far_stumps_m']))
        for a in r['attempts']:
            if not a.get('accepted') or 'anchors' not in a:continue
            f=a['reference_source_frame'];key=(eid,f)
            if key in seen:continue
            seen.add(key);q=np.float32(a['anchors']);im=read_frame(root,e,f-round(e['start']*info['fps']),info)
            if q.shape!=(4,2) or not np.isfinite(q).all() or not cv2.isContourConvex(q) or not ((q[:,0]>=0)&(q[:,0]<1280)&(q[:,1]>=0)&(q[:,1]<720)).all() or q[1,0]<=q[0,0] or q[2:,1].mean()<=q[:2,1].mean():continue
            t=surface_template(im,q);gr=contrast(im);name=f'{eid}_{f}';bank.append(dict(id=name,event=eid,q=q,template=t,contrast=gr));overlay=im.copy();cv2.polylines(overlay,[np.rint(q).astype('int32')],True,(255,220,0),2);cv2.imwrite(str(out/'reference_bank'/(name+'.jpg')),overlay)
    return bank,baseline

def overlay(im,result,path,label,p=None,truth=None):
    im=im.copy()
    if result.get('polygon'):
        q=np.float32(result['polygon']);cv2.polylines(im,[np.rint(q).astype('int32')],True,(255,220,0),2)
        for a in q:cv2.circle(im,tuple(np.rint(a).astype(int)),6,(255,220,0),2)
    if truth is not None:
        for a in truth:cv2.circle(im,tuple(np.rint(a).astype(int)),6,(0,255,255),2)
    if p is not None:cv2.drawMarker(im,tuple(np.rint(p).astype(int)),(0,165,255),cv2.MARKER_DIAMOND,20,2)
    cv2.putText(im,label,(15,30),0,.65,(255,255,255),2);cv2.putText(im,'DEVELOPMENT ONLY | ground contact not verified',(15,56),0,.6,(0,255,255),2);cv2.imwrite(str(path),im);return cv2.resize(im,(640,360))

def run(root,audit_path,annotations,out):
    cv2.setNumThreads(2);s=json.loads((root/'summary.json').read_text(encoding='utf-8-sig'));audit=load_audit(audit_path);info=s['video'];events={e['event']:e for e in s['events']}
    if s['id']!=audit['dataset'] or (info['width'],info['height'])!=(1280,720):raise ValueError('Pilot requires matching audit and 1280x720 source')
    if any(e['asset']!=f'{s["id"]}/{e["event"]}/' for e in s['events']):raise ValueError('Asset identity mismatch')
    out.mkdir(parents=True,exist_ok=False);(out/'reference_bank').mkdir();bank,base=build_bank(root,s,audit,out);print('Reference bank:',len(bank),'frames',flush=True)
    if len(bank)<2:raise ValueError('Insufficient audit references')
    records=[];cache={};baseids={b['event'] for b in base};tiles=[]
    for e in s['events']:
        if e['event'] in baseids:print(e['event'],'existing mapping retained',flush=True);continue
        for b in e['bounce']:
            f=b['candidate_frame'];local=f-round(e['start']*info['fps']);p=np.float32([b['x'],b['y']]);point_check(root,e,b);im=read_frame(root,e,local,info);r=fit(im,bank,e['event']);cache[(e['event'],f)]=r
            row=dict(event=e['event'],frame=f,rank=b['rank'],ground_contact_verified=False,selected_bounce=False,**r);repeat=bool(b.get('possible_near_repeat') or (local>0 and near_repeat(im,read_frame(root,e,local-1,info))));row['near_repeat']=repeat;row['projection_accepted']=False
            if r['accepted']:
                q=np.float32(r['polygon']);v=metric(q,p);valid=bool(np.isfinite(v).all() and -1.32<=v[0]<=1.32 and 1.22<=v[1]<=18.90);row['projection_accepted']=valid and not repeat
                if valid:row.update(conditional_lateral_m=float(v[0]),conditional_distance_from_far_stumps_m=float(v[1]))
                if repeat:row['projection_reason']='Near-repeat timing; withheld'
                elif not valid:row['projection_reason']='Outside supported crease rectangle'
            tile=overlay(im,r,out/f'{e["event"]}_B{b["rank"]}.jpg',f'{e["event"]} B{b["rank"]} | '+('conditional geometry' if row['projection_accepted'] else 'withheld'),p);records.append(row)
            print(e['event'],b['rank'],f,'GEOMETRY PASS' if row['projection_accepted'] else 'WITHHELD',r['reason'],flush=True)
    validation=[]
    if annotations:
        doc=json.loads(annotations.read_text(encoding='utf-8-sig'))
        for f in doc['frames']:
            e=events[f['event']];assert f['source_frame']-round(e['start']*info['fps'])==f['local_frame'];p=np.array([[p['x'],p['y']] for p in doc['records'][f['id']]['points']]);vis=[p['v']==2 for p in doc['records'][f['id']]['points']];im=read_frame(root,e,f['local_frame'],info);r=cache.get((e['event'],f['source_frame'])) or fit(im,bank,e['event']);v=dict(id=f['id'],event=e['event'],full=all(vis),accepted=r['accepted'],pair_max_error_px=None,stump_error_px=None,near_max_error_px=None,metric_grid_max_depth_error_m=None)
            if r['accepted']:
                q=np.float32(r['polygon']);v['pair_max_error_px']=float(np.max(np.linalg.norm(q[:2]-p[:2],axis=1)));st=project([[0,0]],np.linalg.inv(cv2.getPerspectiveTransform(q,WORLD)))[0];v['stump_error_px']=float(np.linalg.norm(st-p[4]));
                if all(vis):
                    near=p[2:4][np.argsort(p[2:4,0])[::-1]];actual=np.float32(np.vstack([p[:2],near]));v['near_max_error_px']=float(np.max(np.linalg.norm(q[2:]-near,axis=1)));grid=np.float32([[x,y] for x in [-.9,0,.9] for y in [3,6,9,12,15,18]]);pix=project(grid,np.linalg.inv(cv2.getPerspectiveTransform(actual,WORLD)));mapped=project(pix,cv2.getPerspectiveTransform(q,WORLD));v['metric_grid_max_depth_error_m']=float(np.max(np.abs(mapped[:,1]-grid[:,1])))
            validation.append(v);print('Evaluation',f['id'],v['pair_max_error_px'],v['stump_error_px'],v['near_max_error_px'],flush=True)
            if not all(vis):tiles.append(overlay(im,r,out/(f['id']+'_validation.jpg'),f['id']+' | cyan: projected; yellow: annotated',truth=p[np.array(vis)]))
    newids=sorted({r['event'] for r in records if r['projection_accepted']});report=dict(dataset=s['id'],reference_frames=len(bank),baseline=base,additional_candidate_projections=sum(r['projection_accepted'] for r in records),additional_deliveries=newids,combined_conditional_coverage=len(baseids|set(newids)),selected_bounces=0,verified_ground_contacts=0,records=records,annotation_evaluation=validation,summary_sha256=digest(root/'summary.json'),audit_sha256=digest(audit_path),limitations='Same-match development only; camera similarity assumption; old reference audit not independently proven; far-end orientation not independently identified; no production integration or physical contact verification.')
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');
    if tiles:
        if len(tiles)%2:tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out/'review.jpg'),np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)]))
    with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob('*'):
            if f.is_file():z.write(f,f.relative_to(out))
    print('Combined conditional delivery coverage:',report['combined_conditional_coverage'],'/',len(events));print('Output:',out.with_suffix('.zip'));return report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--dataset',default='match03');p.add_argument('--dataset-dir',type=Path);p.add_argument('--audit',type=Path,required=True);p.add_argument('--annotations',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();root=a.dataset_dir or a.root/'data/results'/a.dataset;out=a.out or a.root/'data/virtual_pitch_mapper_v1'/datetime.now().strftime('%Y%m%d_%H%M%S_%f');run(root,a.audit,a.annotations,out)
if __name__=='__main__':main()

"""Downstream cricket delivery segmentation, development v1.
Inputs: normalized OCR records, wicket events, and event search windows.
Requires the regression-tested delivery_localizer.py alongside this module.
No models are loaded. All intervals are half-open, in source-video seconds.
"""
from pathlib import Path
import math
import os
import subprocess
import tempfile
import cv2
import numpy as np
import pandas as pd


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open {path}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if min(fps, frames, width, height) <= 0:
            raise ValueError('Invalid video metadata')
        return dict(fps=fps, frames=frames, width=width, height=height, duration=frames/fps)
    finally:
        cap.release()


def extract_cscm_features(frame):
    frame = cv2.resize(frame[:int(frame.shape[0]*.85), :], (320,180))
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([35,40,40]), np.array([95,255,255]))
    brown = cv2.inRange(hsv, np.array([8,25,60]), np.array([35,210,240]))
    return float((green > 0).mean()), float((brown[:,120:200] > 0).mean())


def merge_windows(clip_plan):
    merged = []
    for s,e in sorted(zip(clip_plan['clip_start'], clip_plan['clip_end'])):
        s,e = float(s),float(e)
        if not math.isfinite(s) or not math.isfinite(e) or s < 0 or e <= s:
            raise ValueError('Invalid search window')
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(e,merged[-1][1])
        else:
            merged.append([s,e])
    return pd.DataFrame([dict(temporal_group=i,start=s,end=e) for i,(s,e) in enumerate(merged,1)],columns=['temporal_group','start','end'])


def scan_windows(video_path, windows, group_col, target_fps, global_grid=False):
    """Scan each window from its own start, or use a video-wide sampling grid.
    Checks every planned sampled frame; no checkpoint or global state is read.
    """
    info = video_info(video_path)
    fps = info['fps']
    if target_fps <= 0: raise ValueError('target_fps must be positive')
    stride = max(1, round(fps/target_fps))
    records = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        for row in windows.to_dict('records'):
            s,e = float(row['start']),float(row['end'])
            if not 0 <= s < e <= info['duration'] + 1e-6:
                raise ValueError(f'Window outside video: {s}, {e}')
            first = math.ceil(s*fps-1e-7)
            if global_grid: first = ((first+stride-1)//stride)*stride
            last = min(info['frames'],math.ceil(e*fps-1e-7))
            if first >= last: continue
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
                raise RuntimeError(f'Cannot seek to frame {first}')
            for n in range(first,last):
                if not cap.grab(): raise RuntimeError(f'Decode failed at frame {n}')
                if (n-first)%stride: continue
                ok, frame = cap.retrieve()
                if not ok: raise RuntimeError(f'Retrieve failed at frame {n}')
                g,b = extract_cscm_features(frame)
                records.append({group_col:row[group_col], 'frame_number':n,
                    'timestamp':round(n/fps,3), 'green_ratio':g,'central_brown_ratio':b,
                    'strict_prediction':int(.25<=g<=.90 and b>=.40),
                    'relaxed_prediction':int(.20<=g<=.95 and b>=.32)})
    finally:
        cap.release()
    return pd.DataFrame(records,columns=[group_col,'frame_number','timestamp','green_ratio','central_brown_ratio','strict_prediction','relaxed_prediction']),fps,stride


def positive_runs(samples, windows, group_col, fps, stride, relaxed=False):
    records = []
    pred = 'relaxed_prediction' if relaxed else 'strict_prediction'
    limits = windows.set_index(group_col)['end'].to_dict()
    for key, group in samples.groupby(group_col,sort=True):
        group = group.sort_values('frame_number').copy()
        group['run'] = ((group[pred]!=group[pred].shift()) | (group['frame_number'].diff()>stride)).cumsum()
        for _,run in group[group[pred]==1].groupby('run'):
            s = float(run['timestamp'].iloc[0]); e = min(float(limits[key]),float(run['timestamp'].iloc[-1])+stride/fps)
            if e<=s: continue
            support = int(run['strict_prediction'].sum())
            records.append({group_col:key,'start':round(s,3),'end':round(e,3),'duration':round(e-s,3),
                'support_frames':len(run),'strict_support':support,
                'mean_green_ratio':round(run['green_ratio'].mean(),3),
                'mean_brown_ratio':round(run['central_brown_ratio'].mean(),3),
                'short_view':e-s<.6,
                'recovery_type':'Strict rule supported' if support else 'Relaxed rule only'})
    cols=[group_col,'start','end','duration','support_frames','strict_support','mean_green_ratio','mean_brown_ratio','short_view','recovery_type']
    df=pd.DataFrame(records,columns=cols)
    df.insert(0,'recovery_id' if relaxed else 'interval_id',range(1,len(df)+1))
    return df


def generate_recovery_windows(selection_df, events_df, max_lookback=60., previous_margin=2., innings_boundaries=None):
    records=[]
    boundaries = list(innings_boundaries or [])
    for row in selection_df[selection_df['delivery_start'].isna()].to_dict('records'):
        inn,w,anchor=int(row['innings']),int(row['wicket_number']),float(row['event_timestamp'])
        event=events_df[(events_df['innings']==inn)&(events_df['wickets_after']==w)].iloc[0]
        prev=selection_df[(selection_df['innings']==inn)&(selection_df['wicket_number']<w)&selection_df['delivery_end'].notna()&(selection_df['delivery_end']<anchor)].sort_values('wicket_number')
        start=max(0.,anchor-max_lookback)
        if inn>1 and len(boundaries)>=inn-1: start=max(start,float(boundaries[inn-2]))
        prev_end=float(prev.iloc[-1]['delivery_end']) if len(prev) else np.nan
        if pd.notna(prev_end): start=max(start,prev_end-previous_margin)
        if start>=anchor: continue
        records.append(dict(event_id=row['event_id'],start=round(start,3),end=round(anchor,3),score_before=event['score_before'],score_after=event['score_after'],previous_delivery_end=prev_end,window_duration=round(anchor-start,3)))
    return pd.DataFrame(records,columns=['event_id','start','end','score_before','score_after','previous_delivery_end','window_duration'])


def recover_deliveries(video_path, ocr_df, events_df, selection_df, innings_boundaries=None, max_lookback=60., previous_margin=2., target_fps=12.5, tolerance=.6):
    from delivery_localizer import analyse_context
    windows=generate_recovery_windows(selection_df,events_df,max_lookback,previous_margin,innings_boundaries)
    samples,fps,stride=scan_windows(video_path,windows,'event_id',target_fps)
    views=positive_runs(samples,windows,'event_id',fps,stride,relaxed=True)
    records=[]
    event_map={f'I{int(r.innings)}_W{int(r.wickets_after):02d}':r for _,r in events_df.iterrows()}
    wm=windows.set_index('event_id')
    for _,r in views.iterrows():
        event=event_map[r.event_id]; w=wm.loc[r.event_id]
        context=analyse_context(ocr_df,event,r.start,r.end,w.start,w.end,tolerance)
        pre,post,near=context['pre_support'],context['post_support'],context['nearby_pre_support']
        if pre and not post: assessment='Direct pre-wicket support'
        elif pre and post: assessment='Mixed score - review'
        elif post: assessment='Post-wicket score'
        elif near: assessment='Nearby pre-wicket support'
        elif context['earlier_support']: assessment='Earlier score - review'
        else: assessment='Insufficient OCR evidence'
        records.append({**r.to_dict(),**context,'assessment':assessment})
    fusion=pd.DataFrame(records)
    selected=pd.DataFrame(columns=list(views.columns)+['assessment','recovery_priority'])
    if len(fusion):
        priority={'Direct pre-wicket support':3,'Nearby pre-wicket support':2}
        eligible=fusion[fusion.assessment.isin(priority)].copy()
        eligible['recovery_priority']=eligible.assessment.map(priority)
        selected=eligible.sort_values(['recovery_priority','pre_support','strict_support','duration'],ascending=False,kind='stable').drop_duplicates('event_id').reset_index(drop=True)
    complete=selection_df.copy()
    complete['candidate_source']='OVEF V1'; complete['recovery_id']=np.nan
    for _,r in selected.iterrows():
        mask=(complete.event_id==r.event_id)&complete.delivery_start.isna()
        for k,v in {'delivery_start':r.start,'delivery_end':r.end,'duration':r.duration,'recovery_id':r.recovery_id,'candidate_source':'Adaptive recovery','selection_status':'Recovered supported candidate' if r.recovery_priority==3 else 'Recovered weak candidate - review'}.items():
            complete.loc[mask,k]=v
    complete['overlap_review']=False
    # Do not treat overlapping candidates as automatically verified deliveries.
    valid=complete[complete.delivery_start.notna()].sort_values('delivery_start')
    for i,a in valid.iterrows():
        for j,b in valid.loc[valid.delivery_start<a.delivery_end].iterrows():
            if i!=j and b.delivery_end>a.delivery_start: complete.loc[[i,j],'overlap_review']=True
    return dict(windows=windows,samples=samples,views=views,fusion=fusion,selected=selected,complete=complete,fps=fps,stride=stride)


def local_features(frame):
    frame=cv2.resize(frame[:int(frame.shape[0]*.85),:],(320,180))
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    hist=cv2.calcHist([hsv],[0,1],None,[32,32],[0,180,0,256])
    hist=cv2.normalize(hist,None,norm_type=cv2.NORM_L1)
    gray=cv2.GaussianBlur(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(5,5),0)
    return hist,gray,cv2.Canny(gray,50,150)


def detect_local_cuts(video_path,start,end,sample_stride=2):
    cap=cv2.VideoCapture(str(video_path)); previous=None; records=[]
    try:
        if not cap.isOpened(): raise ValueError('Cannot open source video')
        fps=cap.get(cv2.CAP_PROP_FPS)
        first=max(0,math.floor(start*fps)); last=min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),math.ceil(end*fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES,first)
        for n in range(first,last):
            ok,frame=cap.read()
            if not ok: raise RuntimeError(f'Decode failed at {n}')
            if (n-first)%sample_stride: continue
            hist,gray,edges=local_features(frame)
            if previous is not None:
                h,p,d=previous
                hd=cv2.compareHist(h,hist,cv2.HISTCMP_BHATTACHARYYA)
                pdiff=cv2.absdiff(p,gray).mean()/255
                ed=cv2.absdiff(d,edges).mean()/255
                if (hd>.32 and pdiff>.10) or pdiff>.20 or (ed>.12 and pdiff>.12): records.append((n/fps,.4*hd+.35*pdiff+.25*ed))
            previous=(hist,gray,edges)
    finally: cap.release()
    cuts=[]
    for t,score in sorted(records,key=lambda r:r[1],reverse=True):
        if all(abs(t-x)>=.24 for x in cuts): cuts.append(t)
    return sorted(cuts)


def refine_deliveries(video_path, complete_df, pre_padding=2.5, post_padding=2., sample_stride=2):
    duration=video_info(video_path)['duration']; records=[]
    for r in complete_df.to_dict('records'):
        if pd.isna(r['delivery_start']) or pd.isna(r['delivery_end']): continue
        s,e=float(r['delivery_start']),float(r['delivery_end'])
        if not 0<=s<e<=duration+1e-6: raise ValueError(f'Invalid candidate {r["event_id"]}')
        a,b=max(0,s-pre_padding),min(duration,e+post_padding)
        cuts=detect_local_cuts(video_path,a,b,sample_stride)
        prev=[t for t in cuts if t<=s]; after=[t for t in cuts if t>=e]; inside=[t for t in cuts if s<t<e]
        start=max(prev) if prev else a; end=min(after) if after else b
        records.append({**{k:r[k] for k in ['event_id','innings','wicket_number','score_before','score_after']},'core_start':s,'core_end':e,'core_duration':round(e-s,3),'refined_start':round(start,3),'refined_end':round(end,3),'refined_duration':round(end-start,3),'detected_cuts':len(cuts),'internal_cuts':len(inside),'start_method':'Camera boundary' if prev else 'Padding limit','end_method':'Camera boundary' if after else 'Padding limit','boundary_status':'Internal cut - review' if inside else 'Candidate boundary'})
    return pd.DataFrame(records,columns=['event_id','innings','wicket_number','score_before','score_after','core_start','core_end','core_duration','refined_start','refined_end','refined_duration','detected_cuts','internal_cuts','start_method','end_method','boundary_status'])


def extract_deliveries(video_path, segments_df, output_dir, match_id, crf=18, preset='fast'):
    """Write validated CFR clips; refuse to overwrite existing files."""
    info=video_info(video_path); fps=info['fps']; out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    records=[]
    for r in segments_df.to_dict('records'):
        filename=f'{match_id}_{r["event_id"]}_refined.mp4'; dest=out/filename
        first=max(0,math.floor(r['refined_start']*fps+1e-7)); last=min(info['frames'],math.ceil(r['refined_end']*fps-1e-7)); n=last-first
        record=dict(event_id=r['event_id'],filename=filename,source_start_frame=first,source_end_frame_exclusive=last,actual_start=first/fps,actual_end=last/fps,expected_frames=n)
        try:
            if n<=0: raise ValueError('Empty interval')
            if dest.exists(): raise FileExistsError(f'Output already exists: {dest}')
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                p=Path(tmp)/filename
                subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{first/fps:.6f}','-i',str(video_path),'-map','0:v:0','-frames:v',str(n),'-c:v','libx264','-preset',preset,'-crf',str(crf),'-pix_fmt','yuv420p','-an',str(p)],check=True,capture_output=True)
                v=video_info(p); cap=cv2.VideoCapture(str(p)); count=0
                try:
                    while cap.grab():
                        ok,_=cap.retrieve()
                        if not ok: break
                        count+=1
                finally: cap.release()
                if count!=n or abs(v['fps']-fps)>.01 or (v['width'],v['height'])!=(info['width'],info['height']): raise ValueError('Clip validation failed')
                record.update(decoded_frames=count,actual_duration=count/v['fps'],fps=v['fps'],resolution=f"{v['width']}x{v['height']}",size_mb=p.stat().st_size/1024**2,status='Success')
                os.replace(p,dest)
        except Exception as exc: record.update(status='Failed',error=str(exc))
        records.append(record)
    return pd.DataFrame(records)


def run_delivery_pipeline(video_path, ocr_df, events_df, clip_plan_df, *, intervals_df=None, innings_boundaries=None, config=None, output_dir=None, match_id='match'):
    """Run downstream stages. If intervals_df is supplied, skip initial video scanning.
    Config consumes existing numeric sampling/padding settings; visual thresholds and
    ranking rules are fixed to the Match 01 development versions.
    Output clips are optional. Requires normalized score schema and candidate search plan.
    """
    from delivery_localizer import fuse_deliveries
    cfg=config or {}; sc=cfg.get('scene_classification',{}); rc=cfg.get('automatic_recovery',{}); bc=cfg.get('boundary_refinement',{}); ec=cfg.get('evidence_fusion',{}); xc=cfg.get('video_extraction',{})
    for name,frame,cols in [('ocr',ocr_df,['timestamp','raw_score','status']),('events',events_df,['innings','wickets_after','score_before','score_after','refined_timestamp']),('clip plan',clip_plan_df,['innings','wicket_number','clip_start','clip_end'])]:
        missing=set(cols)-set(frame.columns)
        if missing: raise ValueError(f'{name} missing columns: {sorted(missing)}')
    if events_df.duplicated(['innings','wickets_after']).any(): raise ValueError('Duplicate event keys')
    if clip_plan_df.duplicated(['innings','wicket_number']).any(): raise ValueError('Duplicate search plans')
    if events_df.empty: return dict(status='No wicket candidates',complete=pd.DataFrame(),refined=pd.DataFrame())
    windows=merge_windows(clip_plan_df); dense=None
    if intervals_df is None:
        dense,fps,stride=scan_windows(video_path,windows,'temporal_group',sc.get('sampling_fps',5.),global_grid=True)
        intervals_df=positive_runs(dense,windows,'temporal_group',fps,stride)
    fusion,initial=fuse_deliveries(ocr_df,events_df,clip_plan_df,intervals_df,tolerance=ec.get('ocr_context_tolerance',.6))
    recovery=recover_deliveries(video_path,ocr_df,events_df,initial,innings_boundaries,rc.get('maximum_lookback',60.),rc.get('previous_delivery_margin',2.),rc.get('target_sampling_fps',12.5),ec.get('ocr_context_tolerance',.6))
    complete=recovery['complete']; refined=refine_deliveries(video_path,complete,bc.get('pre_padding',2.5),bc.get('post_padding',2.),bc.get('sample_stride',2))
    extracted=None
    if output_dir is not None: extracted=extract_deliveries(video_path,refined,output_dir,match_id,xc.get('crf',18),xc.get('preset','fast'))
    return dict(status='Candidates generated',windows=windows,dense=dense,intervals=intervals_df,fusion=fusion,initial=initial,recovery=recovery,complete=complete,refined=refined,extracted=extracted)

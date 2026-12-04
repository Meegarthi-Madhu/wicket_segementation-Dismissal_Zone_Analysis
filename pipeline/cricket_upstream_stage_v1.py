"""Upstream planning and evidence generation.
Source notebook cells 429,430,469,470,478. No reference inputs.
Canonical score_result.corrected_df.raw_score is R-W regardless of broadcast format.
Temporal detection uses nearest native frame to window-relative 15 Hz grid;
original fixed-stride CSCM and native adjacent-frame camera comparison unchanged.
"""
import math
from bisect import bisect_right
import cv2
import numpy as np
import pandas as pd
from scoreboard_pipeline import resolve_score_format


def ocr_schedule(fps, count, target=2.0):
    if not (math.isfinite(fps) and math.isfinite(target) and 0 < target <= fps and count > 0):
        raise ValueError('Invalid frame rate or count')
    return sorted(set(f for i in range(math.ceil(count/fps*target))
                      if (f := round(i*(1/target)*fps)) < count))


def window_frames(start, end, fps, count):
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= count/fps+1e-6):
        raise ValueError('Invalid window')
    first = int(np.floor(start*fps))
    last = min(count,int(np.ceil(end*fps)))
    if first >= last: raise ValueError('Empty frame window')
    return first,last


def temporal_schedule(first,last,fps,target=15.0):
    if not (0 <= first < last and math.isfinite(fps) and fps > 0 and 0 < target):
        raise ValueError('Invalid temporal schedule')
    if fps <= target: return list(range(first,last))
    return sorted(set(f for i in range(math.ceil((last-first)/fps*target))
                      if (f := first+round(i*(1/target)*fps)) < last))


def build_search_plan(events, ocr, boundaries, duration):
    delay=[]; plans=[]
    for _,event in events.iterrows():
        inn=int(event['innings']); anchor=float(event['refined_timestamp'])
        old_runs,old_wickets=map(int,event['score_before'].split('-'))
        prev=[]
        for record in ocr.to_dict('records'):
            t=float(record['timestamp'])
            if t>=anchor or 1+bisect_right(boundaries,t)!=inn or record['status']!='Provisional': continue
            r=resolve_score_format(record['raw_score'],known_format='R-W')
            if r['runs']==old_runs and r['wickets']==old_wickets: prev.append(t)
        last=max(prev) if prev else np.nan
        gap=round(anchor-last,3) if pd.notna(last) else np.nan
        announcement=event['announcement_time']
        delay.append(dict(innings=inn,wicket_number=int(event['wickets_after']),score_before=event['score_before'],score_after=event['score_after'],last_previous_score=last,announcement_time=announcement,refined_timestamp=anchor,observation_gap=gap,extended_review_required=pd.isna(gap) or gap>8))
        evidence=min(anchor,float(announcement)) if pd.notna(announcement) else anchor
        start=evidence-10; end=anchor+4; strategy='Normal window'
        if pd.isna(gap) or gap>8:
            start=evidence-35
            if pd.notna(last): start=min(start,last-20)
            strategy='Extended investigation window'
        elif gap>3:
            start=evidence-15
            if pd.notna(last): start=min(start,last-5)
            strategy='Delayed update window'
        start=max(0 if inn==1 else boundaries[inn-2],start)
        end=min(boundaries[inn-1] if inn<=len(boundaries) else duration,end)
        if end<=start: raise ValueError('Invalid search plan')
        plans.append(dict(innings=inn,wicket_number=int(event['wickets_after']),score_after=event['score_after'],event_timestamp=anchor,clip_start=round(start,3),clip_end=round(end,3),clip_duration=round(end-start,3),segmentation_strategy=strategy))
    return pd.DataFrame(delay),pd.DataFrame(plans)


def build_temporal_windows(complete,boundaries,duration):
    rows=[]; unresolved=[]
    for _,r in complete.iterrows():
        inn=int(r['innings']); a=r['delivery_start']; b=r['delivery_end']
        if pd.isna(a) or pd.isna(b) or b<=a:
            unresolved.append(r['event_id']); continue
        start=max(0 if inn==1 else boundaries[inn-2],a-6)
        end=min(boundaries[inn-1] if inn<=len(boundaries) else duration,b+3)
        if end<=start: unresolved.append(r['event_id']); continue
        rows.append(dict(event_id=r['event_id'],innings=inn,wicket_number=r['wicket_number'],core_start=a,core_end=b,search_start=round(start,3),search_end=round(end,3),duration=round(end-start,3)))
    return pd.DataFrame(rows,columns=['event_id','innings','wicket_number','core_start','core_end','search_start','search_end','duration']),unresolved


def get_detections(result, class_name):
    detections=[]
    if result.boxes is None: return detections
    for box in result.boxes:
        name=result.names[int(box.cls.item())]
        if name.lower().strip()!=class_name: continue
        x1,y1,x2,y2=box.xyxy[0].cpu().tolist()
        detections.append(dict(**{'class':name},confidence=float(box.conf.item()),xyxy=[x1,y1,x2,y2],center_x=(x1+x2)/2,center_y=(y1+y2)/2))
    return detections


def frame_features(frame):
    frame=cv2.resize(frame[:int(frame.shape[0]*.85)],(320,180))
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    hist=cv2.normalize(cv2.calcHist([hsv],[0,1],None,[32,32],[0,180,0,256]),None)
    return hsv,gray,hist


def compare_features(current,previous):
    hsv,gray,hist=current; old_hsv,old_gray,old_hist=previous
    hsv_diff=np.abs(hsv.astype(np.float32)-old_hsv.astype(np.float32))
    hue_diff=np.minimum(hsv_diff[:,:,0],180-hsv_diff[:,:,0]).mean()/90
    sat_diff=hsv_diff[:,:,1].mean()/255
    val_diff=hsv_diff[:,:,2].mean()/255
    content_diff=(hue_diff+sat_diff+val_diff)/3
    pixel_diff=cv2.absdiff(gray,old_gray).mean()/255
    hist_diff=cv2.compareHist(hist,old_hist,cv2.HISTCMP_BHATTACHARYYA)
    return dict(content_diff=content_diff,pixel_diff=pixel_diff,hist_diff=hist_diff,cut_score=.4*content_diff+.3*pixel_diff+.3*hist_diff)


TEMP_COLUMNS=['event_id','frame_index','timestamp','ball_detected','pitch_detected','ball_count','pitch_count','ball_confidence','pitch_confidence','ball_boxes','pitch_boxes','both_detected']
DENSE_COLUMNS=['event_id','frame_index','timestamp','content_diff','pixel_diff','hist_diff','cut_score']


def collect_window_evidence(video_path,window,ball_model=None,pitch_model=None,device='cpu',batch_size=8):
    """One event at a time, suitable for caller-managed atomic checkpoints.
    Both models omitted means camera-only mode (no model inference).
    """
    if (ball_model is None)!=(pitch_model is None) or batch_size<1: raise ValueError('Invalid model pair or batch size')
    cap=cv2.VideoCapture(str(video_path)); temporal=[]; dense=[]
    try:
        if not cap.isOpened(): raise RuntimeError('Cannot open video')
        fps=cap.get(cv2.CAP_PROP_FPS); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        first,last=window_frames(window['search_start'],window['search_end'],fps,count)
        selected=set(temporal_schedule(first,last,fps))
        if not cap.set(cv2.CAP_PROP_POS_FRAMES,first): raise RuntimeError('Cannot seek')
        previous=None; frames=[]; metadata=[]
        def flush():
            if not frames: return
            br=ball_model.predict(source=frames,imgsz=960,conf=.15,device=device,verbose=False,half=False)
            pr=pitch_model.predict(source=frames,imgsz=640,conf=.25,device=device,verbose=False,half=False)
            if len(br)!=len(metadata) or len(pr)!=len(metadata): raise RuntimeError('Inference count mismatch')
            for meta,ball,pitch in zip(metadata,br,pr):
                balls=get_detections(ball,'ball'); pitches=get_detections(pitch,'pitch')
                temporal.append(dict(**meta,ball_detected=bool(balls),pitch_detected=bool(pitches),ball_count=len(balls),pitch_count=len(pitches),ball_confidence=max([b['confidence'] for b in balls],default=0.),pitch_confidence=max([p['confidence'] for p in pitches],default=0.),ball_boxes=balls,pitch_boxes=pitches,both_detected=bool(balls and pitches)))
            frames.clear(); metadata.clear()
        for idx in range(first,last):
            ok,frame=cap.read()
            if not ok: raise RuntimeError(f'Decode failed at {idx}')
            meta=dict(event_id=window['event_id'],frame_index=idx,timestamp=idx/fps)
            current=frame_features(frame)
            if previous is not None: dense.append(dict(**meta,**compare_features(current,previous)))
            previous=current
            if ball_model is not None and idx in selected:
                frames.append(frame); metadata.append(meta)
                if len(frames)>=batch_size: flush()
        flush()
    finally: cap.release()
    return pd.DataFrame(temporal,columns=TEMP_COLUMNS),pd.DataFrame(dense,columns=DENSE_COLUMNS)

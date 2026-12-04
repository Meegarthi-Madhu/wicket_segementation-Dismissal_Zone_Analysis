"""Native frame evidence, recovered from notebook cells 507, 552, 557-559, 600.
Uses source frames, not re-encoded clips. Caller may checkpoint each event.
Replay input is for development regression only, never for independent inference.
"""
import cv2
import numpy as np
import pandas as pd
from cricket_upstream_stage_v1 import TEMP_COLUMNS, get_detections

FULL_COLUMNS = TEMP_COLUMNS + ['clip_timestamp','frame_origin','pitch_evaluated']
REPEAT_COLUMNS = ['event_id','previous_frame','current_frame','mean_absolute_difference','changed_pixel_pct','exact_repeat','possible_near_repeat']


def bounds(segment):
    a,b = int(segment['refined_start_frame']),int(segment['refined_end_frame'])
    if a<0 or b<=a: raise ValueError('Invalid segment')
    return a,b


def plan_native_frames(segments, temporal):
    if segments['event_id'].duplicated().any(): raise ValueError('Duplicate event')
    if temporal.duplicated(['event_id','frame_index']).any(): raise ValueError('Duplicate temporal frame')
    plans=[]
    for s in segments.to_dict('records'):
        a,b=bounds(s); event=s['event_id']
        cached=temporal.loc[(temporal.event_id==event)&(temporal.frame_index>=a)&(temporal.frame_index<b)]
        plans.append(dict(event_id=event,total_frames=b-a,cached_frames=len(cached),missing_frames=b-a-len(cached)))
    return pd.DataFrame(plans,columns=['event_id','total_frames','cached_frames','missing_frames'])


def collect_native_evidence(video_path, segment, temporal, *, ball_model=None, device='cpu', batch_size=8, replay=None):
    """Return full native ball observations and adjacent-frame repeat audit for one event.
    Temporal observations are reused; missing frames require a model or explicit replay.
    In replay mode only ball boxes from missing-frame cached observations are reused.
    """
    if batch_size<1 or (ball_model is not None and replay is not None): raise ValueError('Invalid inference mode')
    a,b=bounds(segment); event=segment['event_id']
    selected=temporal.loc[(temporal.event_id==event)&(temporal.frame_index>=a)&(temporal.frame_index<b)]
    if selected.frame_index.duplicated().any(): raise ValueError('Duplicate cached frame')
    cached={int(r['frame_index']):r for r in selected.to_dict('records')}
    missing=set(range(a,b))-set(cached)
    if missing and ball_model is None and replay is None: raise ValueError('Missing frame inference required')
    replay_map={}
    if replay is not None:
        subset=replay.loc[(replay.event_id==event)&(replay.frame_index.isin(missing))]
        if subset.frame_index.duplicated().any(): raise ValueError('Duplicate replay frame')
        replay_map={int(r['frame_index']):r['ball_boxes'] for r in subset.to_dict('records')}
        if set(replay_map)!=missing: raise ValueError('Incomplete replay')
    cap=cv2.VideoCapture(str(video_path)); records=[]; repeats=[]; frames=[]; indices=[]
    try:
        if not cap.isOpened(): raise RuntimeError('Cannot open video')
        fps=float(cap.get(cv2.CAP_PROP_FPS)); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isfinite(fps) or fps<=0 or b>count: raise ValueError('Invalid video/segment')
        if not cap.set(cv2.CAP_PROP_POS_FRAMES,a): raise RuntimeError('Cannot seek')
        native_label='New 30 FPS inference' if abs(fps-30)<1e-8 else 'New native FPS inference'
        def add_new(i,boxes):
            records.append(dict(event_id=event,frame_index=i,timestamp=i/fps,clip_timestamp=(i-a)/fps,ball_detected=bool(boxes),ball_count=len(boxes),ball_confidence=max([x['confidence'] for x in boxes],default=0.),ball_boxes=boxes,pitch_detected=pd.NA,pitch_count=pd.NA,pitch_confidence=np.nan,pitch_boxes=None,both_detected=pd.NA,frame_origin=native_label,pitch_evaluated=False))
        def flush():
            if not frames: return
            results=ball_model.predict(source=frames,imgsz=960,conf=.15,device=device,verbose=False,half=False)
            if len(results)!=len(indices): raise RuntimeError('Inference count mismatch')
            for i,result in zip(indices,results): add_new(i,get_detections(result,'ball'))
            frames.clear(); indices.clear()
        previous=None
        for i in range(a,b):
            ok,frame=cap.read()
            if not ok: raise RuntimeError(f'Cannot decode frame {i}')
            area=frame[:int(frame.shape[0]*.85)]
            if previous is not None:
                diff=cv2.absdiff(area,previous); mae=float(diff.mean()); ratio=float((diff.max(axis=2)>8).mean()); exact=bool(np.array_equal(area,previous))
                repeats.append(dict(event_id=event,previous_frame=i-1,current_frame=i,mean_absolute_difference=mae,changed_pixel_pct=ratio*100,exact_repeat=exact,possible_near_repeat=not exact and mae<=.5 and ratio<=.005))
            previous=area.copy()
            if i in cached:
                row={k:cached[i][k] for k in TEMP_COLUMNS}
                if not np.isclose(float(row['timestamp']),i/fps,rtol=0,atol=1e-8): raise ValueError('Cached timestamp mismatch')
                records.append(dict(**row,clip_timestamp=(i-a)/fps,frame_origin='Cached 15 FPS inference',pitch_evaluated=True))
            elif replay is not None: add_new(i,replay_map[i])
            else:
                frames.append(frame); indices.append(i)
                if len(frames)>=batch_size: flush()
        flush()
    finally: cap.release()
    full=pd.DataFrame(records,columns=FULL_COLUMNS).sort_values('frame_index').reset_index(drop=True)
    repeat=pd.DataFrame(repeats,columns=REPEAT_COLUMNS)
    if full.frame_index.tolist()!=list(range(a,b)) or len(repeat)!=b-a-1: raise RuntimeError('Frame coverage mismatch')
    return full,repeat

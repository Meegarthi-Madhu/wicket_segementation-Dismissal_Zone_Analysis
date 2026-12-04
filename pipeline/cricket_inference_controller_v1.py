"""Resumable inference orchestration, V1. No manual-reference inputs.
Use a dedicated output directory per immutable run identity. Trusted local pickles only.
Development cached OCR is permitted only via explicit development mode.
Spatial mapping is deliberately not part of this controller.
"""
from pathlib import Path
import hashlib, json, os, pickle, math
import pandas as pd
from scoreboard_pipeline import scan_video
from score_stage import analyse_score_records
from delivery_pipeline import video_info, run_delivery_pipeline
from cricket_upstream_stage_v1 import (ocr_schedule, build_search_plan, build_temporal_windows,
    collect_window_evidence, TEMP_COLUMNS, DENSE_COLUMNS)
from cricket_delivery_stage_v1 import rank_and_refine
from cricket_native_evidence_v1 import collect_native_evidence, FULL_COLUMNS, REPEAT_COLUMNS
from cricket_trajectory_stage_v2 import run_trajectory_stage, temporal_policy


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024**2), b''): h.update(chunk)
    return h.hexdigest()


def save(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:
        pickle.dump(data,f,protocol=pickle.HIGHEST_PROTOCOL); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def read(path):
    with open(path,'rb') as f: return pickle.load(f)


def localize(video_path, score, config):
    """Exact Phase46A upstream algorithm; only clip floating-roundoff at physical EOF."""
    info=video_info(video_path)
    events=score.get('events_df',pd.DataFrame())
    if score.get('score_result') is None or events.empty:
        return dict(status=score.get('status','Unresolved'), delay=pd.DataFrame(), plan=pd.DataFrame(), complete=pd.DataFrame(), windows=pd.DataFrame(), unresolved=[])
    ocr=score['score_result']['corrected_df']; boundaries=score['automatic_boundaries']
    delay,plan=build_search_plan(events,ocr,boundaries,info['duration'])
    plan=plan.copy()
    plan['clip_end']=plan['clip_end'].clip(upper=info['duration'])
    if (plan.clip_end<=plan.clip_start).any(): raise ValueError('Degenerate search plan')
    result=run_delivery_pipeline(video_path,ocr,events,plan,innings_boundaries=boundaries,config=config,output_dir=None)
    complete=result['complete'].copy()
    windows,unresolved=build_temporal_windows(complete,boundaries,info['duration'])
    windows['search_end']=windows['search_end'].clip(upper=info['duration'])
    if (windows.search_end<=windows.search_start).any(): raise ValueError('Degenerate temporal window')
    return dict(status='Candidates generated',delay=delay,plan=plan,complete=complete,windows=windows,unresolved=unresolved,localization=result)


def run_pipeline(video_path, output_dir, *, config, identity, processor=None, ball_model=None,
                 pitch_model=None, device='cpu', cached_ocr_path=None, development=False,
                 stop_after='trajectory'):
    """Run or resume; no reference annotations accepted. stop_after='localization' permits
    a cheap development regression. 'trajectory' uses live YOLO, one event per checkpoint.
    identity must contain verified code/model/environment fingerprints from caller.
    """
    if stop_after not in ('localization','trajectory'): raise ValueError('Invalid stop_after')
    if cached_ocr_path is not None and not development: raise ValueError('Cached OCR only allowed in development mode')
    video_path=Path(video_path); root=Path(output_dir); root.mkdir(parents=True,exist_ok=True)
    info=video_info(video_path)
    if (info['width'],info['height'])!=(1280,720): raise ValueError('Only 1280x720 validated for trajectory stage')
    temporal_policy(info['fps'])
    if not identity: raise ValueError('Explicit run identity required')
    meta=dict(schema='controller-v1',video_sha256=sha256(video_path),video_info=info,
              config=config,identity=identity,device=str(device),development=development,
              cached_ocr_sha256=sha256(cached_ocr_path) if cached_ocr_path is not None else None)
    # Canonical identity excludes stop_after so interrupted stage runs can continue.
    canonical=json.dumps(meta,sort_keys=True,allow_nan=False)
    meta_path=root/'run_identity.pkl'
    if meta_path.exists():
        if read(meta_path)!=canonical: raise ValueError('Run identity mismatch: use new output directory')
    else:
        if any(root.iterdir()): raise ValueError('Nonempty directory without run identity')
        save(meta_path,canonical)
    def stage(name, fn):
        path=root/(name+'.pkl')
        if path.exists():
            print('Restored:',name); return read(path)
        value=fn(); save(path,value); print('Saved:',name); return value
    def get_records():
        schedule=ocr_schedule(info['fps'],info['frames'])
        if cached_ocr_path is not None:
            cached=read(cached_ocr_path)
            if cached['metadata']['video_sha256']!=meta['video_sha256']: raise ValueError('Cached OCR video mismatch')
            records=cached['records']
        else:
            if processor is None: raise ValueError('Live OCR processor required')
            scanned=scan_video(video_path,root/'ocr_progress.pkl',processor,model_id=canonical,sampling_fps=2.,save_every=10)
            if not scanned['complete']: raise RuntimeError('OCR incomplete')
            records=scanned['records']
        if [r['frame_number'] for r in records]!=schedule: raise ValueError('Incomplete or invalid OCR schedule')
        return records
    records=stage('ocr_records',get_records)
    score=stage('score',lambda:analyse_score_records(records))
    loc=stage('localization',lambda:localize(video_path,score,config))
    result=dict(score=score,localization=loc,video_info=info,status=loc['status'],development=development)
    if stop_after=='localization': return result
    if loc['complete'].empty:
        result['status']='No localized events; see score status'; return result
    if ball_model is None or pitch_model is None: raise ValueError('Live ball and pitch models required')
    temporal=[]; dense=[]
    for w in loc['windows'].to_dict('records'):
        event=w['event_id']
        t,d=stage('temporal_'+event,lambda w=w:collect_window_evidence(video_path,w,ball_model,pitch_model,device=device,batch_size=8))
        temporal.append(t); dense.append(d)
    t=pd.concat(temporal,ignore_index=True) if temporal else pd.DataFrame(columns=TEMP_COLUMNS)
    d=pd.concat(dense,ignore_index=True) if dense else pd.DataFrame(columns=DENSE_COLUMNS)
    delivery=stage('delivery',lambda:rank_and_refine(loc['complete'],loc['windows'],t,d,score['score_result']['corrected_df'],info,'R-W'))
    full=[]; repeats=[]
    for s in delivery['segments_df'].to_dict('records'):
        event=s['event_id']
        f,r=stage('native_'+event,lambda s=s:collect_native_evidence(video_path,s,t,ball_model=ball_model,device=device,batch_size=8))
        full.append(f); repeats.append(r)
    f=pd.concat(full,ignore_index=True) if full else pd.DataFrame(columns=FULL_COLUMNS)
    r=pd.concat(repeats,ignore_index=True) if repeats else pd.DataFrame(columns=REPEAT_COLUMNS)
    trajectory=stage('trajectory',lambda:run_trajectory_stage(f,r,fps=info['fps'],width=info['width'],height=info['height']))
    unresolved=sorted(set(loc['unresolved'])|set(delivery['unresolved_events'])|(set(loc['complete'].event_id)-set(trajectory['tracks'])))
    no_bounce=sorted(e for e,v in trajectory['bounce_candidates'].items() if not v)
    result.update(status='Completed computation - visual verification required',delivery=delivery,temporal=t,dense=d,native=f,repeats=r,trajectory=trajectory,unresolved_events=unresolved,no_bounce_events=no_bounce)
    save(root/'result.pkl',result)
    return result

"""Portable result generation. Uses real source-frame observations, never fabricates locations."""
from pathlib import Path
import json, shutil, subprocess, os, math
import cv2, pandas as pd
from cricket_visualization_stage_v1 import event_assets
from cricket_heatmap_stage_v2 import generate_heatmaps


def json_rows(df):
    return json.loads(df.to_json(orient='records', double_precision=12))


def ensure_ffmpeg(data_dir):
    ff=shutil.which('ffmpeg')
    if ff: return ff
    import imageio_ffmpeg
    src=Path(imageio_ffmpeg.get_ffmpeg_exe()); folder=Path(data_dir)/'bin';folder.mkdir(parents=True,exist_ok=True)
    dst=folder/('ffmpeg.exe' if os.name=='nt' else 'ffmpeg')
    if not dst.exists(): shutil.copy2(src,dst)
    if os.name!='nt':dst.chmod(0o755)
    os.environ['PATH']=str(folder)+os.pathsep+os.environ.get('PATH','')
    return str(dst)


def export_original(source, seg, path, fps, ffmpeg):
    a,b=int(seg['refined_start_frame']),int(seg['refined_end_frame'])
    # Accurate transcoding seek and exact requested count for a constant-frame-rate source.
    subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-y','-ss',f'{a/fps:.9f}','-i',str(source),'-map','0:v:0','-frames:v',str(b-a),'-an','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],check=True)
    cap=cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=b-a: raise RuntimeError('Original clip frame count mismatch')
    finally:cap.release()


def publish(dataset, results_root, info, *, score=None, metrics=None, unresolved=None, progress=None):
    """Write a complete data directory; summary.json is published last."""
    root=Path(results_root);base=root/dataset['id'];base.mkdir(parents=True,exist_ok=True)
    ff=ensure_ffmpeg(root.parent)
    segments=dataset['segments']; tr=dataset['trajectory']; events=[]
    score_df=score.get('events_df',pd.DataFrame()) if score is not None else pd.DataFrame()
    scores={f"I{int(r['innings'])}_W{int(r['wickets_after']):02d}":r for r in json_rows(score_df)}
    for i,s in enumerate(segments.to_dict('records')):
        e=s['event_id'];
        if progress:progress(f'Rendering delivery {i+1}/{len(segments)}: {e}')
        rec=event_assets(dataset,e,root); folder=Path(rec.pop('folder'))
        export_original(dataset['source'],s,folder/'original.mp4',float(info['fps']),ff)
        row=scores.get(e,{})
        rec.update(score_before=row.get('score_before'),score_after=row.get('score_after'),innings=row.get('innings'),event_time=row.get('refined_timestamp'),start=int(s['refined_start_frame'])/float(info['fps']),end=int(s['refined_end_frame'])/float(info['fps']),asset=f'{dataset["id"]}/{e}/',bounce=json_rows(pd.DataFrame(tr['bounce_candidates'].get(e,[]))))
        events.append(rec)
    if progress:progress('Generating count-based heatmaps')
    hm=None
    if events:hm,_=generate_heatmaps(dataset,base/'heatmaps')
    if score is not None:score_df.to_csv(base/'wicket_events.csv',index=False)
    segments.to_csv(base/'delivery_segments.csv',index=False)
    spatial=dataset.get('spatial')
    if spatial is not None:spatial.to_csv(base/'spatial_estimates.csv',index=False)
    summary=dict(id=dataset['id'],name=dataset['name'],mode=dataset['mode'],video={k:float(info[k]) if k in ('fps','duration') else int(info[k]) for k in ('fps','duration','width','height','frames')},events=events,wicket_events=json_rows(score_df),detected_wickets=len(score_df) if score is not None else None,flight_observations=sum(e['flight_points'] for e in events),top_bounce_candidates=sum(e['top_frame'] is not None for e in events),heatmaps=hm,metrics=metrics or [],spatial=json_rows(spatial) if spatial is not None else None,unresolved=list(unresolved or []))
    tmp=base/'summary.tmp';tmp.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(base/'summary.json')
    return summary

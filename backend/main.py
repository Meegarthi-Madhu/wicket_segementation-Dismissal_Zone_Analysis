"""Local-only FastAPI controller. Model inference runs in a single background worker."""
from pathlib import Path
import os, sys, json, time, hashlib, pickle, shutil, threading, uuid, traceback
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data';RESULTS=DATA/'results';UPLOADS=DATA/'uploads'
for d in [DATA,RESULTS,UPLOADS]:d.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'pipeline'));sys.path.insert(0,str(ROOT/'backend'))
os.environ.setdefault('MPLBACKEND','Agg');os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK','True')
os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
from presentation import publish, ensure_ffmpeg
# GPU acceleration 761
from compute_device import inference_device, compute_info, make_ocr
from delivery_pipeline import video_info
from score_stage import analyse_score_records
from cricket_delivery_stage_v1 import rank_and_refine
from cricket_upstream_stage_v1 import collect_window_evidence
from cricket_native_evidence_v1 import collect_native_evidence
from cricket_trajectory_stage_v2 import run_trajectory_stage, temporal_policy, equivalent
from cricket_inference_controller_v1 import run_pipeline
from scoreboard_pipeline import process_cricket_frame

app=FastAPI(title='Cricket Analytics Studio')
POOL=ThreadPoolExecutor(max_workers=1); LOCK=threading.Lock(); jobs={}

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()

def read_json(path):return json.loads(path.read_text(encoding='utf-8'))

def model_file(name):
    path=DATA/'models'/name/'best.pt'
    if not path.is_file():raise ValueError(f'Missing local model: {path.relative_to(ROOT)}')
    mf=DATA/'model_manifest.json'
    if mf.is_file():
        expected=read_json(mf).get(name)
        if expected and sha(path)!=expected:raise ValueError(f'Model fingerprint mismatch: {name}')
    return path

@lru_cache(maxsize=3)
def yolo(name):
    from ultralytics import YOLO
    return YOLO(str(model_file(name)))

@lru_cache(maxsize=1)
def ocr_engine():
    from paddleocr import PaddleOCR
    path=DATA/'models'/'ocr'
    det=path/'PP-OCRv6_medium_det_safetensors';rec=path/'PP-OCRv6_medium_rec_safetensors'
    if not det.is_dir() or not rec.is_dir():raise ValueError('Local OCR files missing. Export OCR weights and run install_ocr.bat.')
    mf=DATA/'ocr_manifest.json'
    if mf.is_file():
        for rel, expected in read_json(mf).items():
            file=path/rel
            if not file.is_file() or sha(file)!=expected:raise ValueError(f'OCR fingerprint mismatch: {rel}')
    return make_ocr(PaddleOCR, dict(text_detection_model_name='PP-OCRv6_medium_det',text_recognition_model_name='PP-OCRv6_medium_rec',text_detection_model_dir=str(det),text_recognition_model_dir=str(rec),engine='transformers',use_doc_orientation_classify=False,use_doc_unwarping=False,use_textline_orientation=False))

def job_update(j,**kw):
    with LOCK:jobs[j].update(kw)

def run_job(j, fn):
    job_update(j,status='running',stage='Starting')
    def progress(s):job_update(j,stage=s)
    try:
        data=fn(progress);job_update(j,status='done',stage=data.get('_auto_pitch_stage','Completed'),result=data['id'],elapsed=round(time.time()-jobs[j]['started'],2))
    except Exception as e:
        traceback.print_exc();job_update(j,status='error',stage='Stopped',error=str(e),elapsed=round(time.time()-jobs[j]['started'],2))

def submit(fn):
    j=uuid.uuid4().hex
    with LOCK:jobs[j]=dict(id=j,status='queued',stage='Queued',started=time.time())
    POOL.submit(run_job,j,fn);return {'job':j}

def verified_video(path,quick=False):
    info=video_info(path);temporal_policy(info['fps'])
    if (info['width'],info['height'])!=(1280,720):raise ValueError('Current validated pipeline requires 1280 × 720 video.')
    if info['frames']<=0 or info['duration']<=0:raise ValueError('Invalid video.')
    if quick and (info['duration']>8 or info['frames']>480):raise ValueError('Quick mode requires one continuous delivery, up to 8 seconds / 480 frames.')
    return info

def analyse(path,mode,key,name,progress):
    info=verified_video(path,mode=='quick')
    device=inference_device()
    progress('Preparing inference on '+device)
    progress('Loading local ball and pitch weights');ball,pitch=yolo('ball'),yolo('pitch')
    score=None;unresolved=[]
    if mode=='quick':
        e='CLIP_01';seg=dict(event_id=e,refined_start_frame=0,refined_end_frame=info['frames'])
        progress('Ball / pitch inference and camera evidence')
        t,_=collect_window_evidence(path,dict(event_id=e,search_start=0.,search_end=info['duration']),ball,pitch,device=device,batch_size=4)
        progress('Native-frame ball inference')
        f,r=collect_native_evidence(path,seg,t,ball_model=ball,device=device,batch_size=4)
        progress('Tracking, hypothesis recovery, flight segmentation and bounce estimation')
        tr=run_trajectory_stage(f,r,fps=info['fps'],width=info['width'],height=info['height']);segments=pd.DataFrame([seg])
        label='Fresh local inference on a user-selected short delivery; wicket identity not established by OCR.'
    else:
        progress('Loading local OCR recognition models');ocr,ocr_device=ocr_engine();score_model=yolo('scorecard')
        progress('Full match: YOLO '+device+' / OCR '+ocr_device)
        cfg=read_json(DATA/'pipeline_config.json');fingerprint={p.name:sha(p) for p in (ROOT/'pipeline').glob('*.py')}
        import importlib.metadata as md
        identity=dict(source_hashes=fingerprint,model_hashes={n:sha(model_file(n)) for n in ('ball','pitch','scorecard')},ocr_hashes=read_json(DATA/'ocr_manifest.json'),packages={n:md.version(n) for n in ('torch','torchvision','transformers','paddleocr','ultralytics','numpy','pandas')})
        identity['ocr_device']=ocr_device
        identity['compute_device']=device
        identity['compute_runtime']=compute_info()
        # New, device-specific checkpoints and output IDs; never overwrite CPU results.
        key += '_gpu761_'+hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:12]
        count=[0];total=__import__('math').ceil(info['duration']*2)
        def process(frame):
            count[0]+=1;progress(f'OCR — {count[0]} newly processed samples (about {total} total; resumed samples excluded)');return process_cricket_frame(frame,score_model,ocr,device=device)
        progress('Resumable full-match pipeline — OCR and inference')
        result=run_pipeline(path,DATA/'runs'/key,config=cfg,identity=identity,processor=process,ball_model=ball,pitch_model=pitch,device=device)
        score=result['score'];unresolved=result.get('unresolved_events',result.get('localization',{}).get('unresolved',[]));segments=result.get('delivery',{}).get('segments_df',pd.DataFrame(columns=['event_id','refined_start_frame','refined_end_frame']));tr=result.get('trajectory',dict(flight_candidates={},bounce_candidates={}))
        label='Fresh full-match local analysis; visual and independent validation pending.'
    return publish(dict(id=key,name=name,mode=label,source=path,segments=segments,trajectory=tr,spatial=None),RESULTS,info,score=score,unresolved=unresolved,progress=progress)

def replay(progress):
    path=DATA/'development.pkl'
    if not path.is_file():raise ValueError('Export the development data from Colab first.')
    # Only this trusted, user-exported local asset is opened. Uploads are video only.
    with path.open('rb') as f:d=pickle.load(f)
    source=DATA/d['source'];
    if sha(source)!=d['source_sha256']:raise ValueError('Development video hash mismatch')
    progress('Recomputing scores from saved OCR records');score=analyse_score_records(d['records'])
    progress('Recomputing ADBR V3 from saved detections');info=video_info(source)
    result=rank_and_refine(d['complete'],d['windows'],d['temporal'],d['dense'],score['score_result']['corrected_df'],info,'R-W');seg=result['segments_df']
    cols=['event_id','shot_id','refined_start_frame','refined_end_frame']
    pd.testing.assert_frame_equal(
        seg[cols].sort_values('event_id').reset_index(drop=True),
        d['segments'][cols].sort_values('event_id').reset_index(drop=True),
        check_dtype=False,
        check_column_type=False,
        check_exact=True
    )
    progress('Recomputing trajectories from saved native observations');tr=run_trajectory_stage(d['native'],d['repeats'],fps=info['fps'],width=info['width'],height=info['height'])
    if not equivalent(tr,d['trajectory']):raise ValueError('Trajectory regression differs from the saved development baseline.')
    key='replay_'+uuid.uuid4().hex[:10]
    return publish(dict(id=key,name='Match 03 | recomputed development results',mode='Live algorithm recomputation from saved OCR and YOLO observations; no fresh detector inference.',source=source,segments=seg,trajectory=tr,spatial=d['spatial']),RESULTS,info,score=score,metrics=d['metrics'],progress=progress)

@app.get('/api/health')
def health():
    import importlib.util
    return dict(status='ready',device='GPU (CUDA)' if inference_device()=='cuda:0' else 'CPU',compute=compute_info(),development=(DATA/'development.pkl').is_file(),models={n:(DATA/'models'/n/'best.pt').is_file() for n in ('ball','pitch','scorecard','pitch_keypoints')},ocr_weights=(DATA/'models/ocr/PP-OCRv6_medium_det_safetensors').is_dir() and (DATA/'models/ocr/PP-OCRv6_medium_rec_safetensors').is_dir(),ocr_package=importlib.util.find_spec('paddleocr') is not None,yolo_package=importlib.util.find_spec('ultralytics') is not None)

@app.get('/api/results')
def results():
    out=[]
    for p in sorted(RESULTS.glob('*/summary.json')):
        try:out.append(read_json(p))
        except (OSError,ValueError):pass
    return out

@app.get('/api/jobs/{j}')
def status(j:str):
    with LOCK:
        if j not in jobs:raise HTTPException(404,'Unknown job')
        return {**jobs[j], 'elapsed':round(jobs[j].get('elapsed',time.time()-jobs[j]['started']),1)}

@app.post('/api/recompute')
def recompute():return submit(replay)

@app.post('/api/analyse')
def upload(video:UploadFile=File(...),mode:str=Form('quick')):
    from video_preprocess import EXTENSIONS, upload_limit_bytes, prepare_video
    limit = upload_limit_bytes()
    if mode not in ('quick','full'):raise HTTPException(400,'Invalid analysis mode')
    ext=Path(video.filename or '').suffix.lower()
    if ext not in EXTENSIONS:raise HTTPException(400,'Unsupported video extension')
    key=mode+'_'+uuid.uuid4().hex[:12];path=UPLOADS/(key+ext);size=0
    try:
        with path.open('wb') as f:
            while True:
                block=video.file.read(1024**2)
                if not block:break
                size+=len(block)
                if size>limit:raise HTTPException(413,f'Maximum upload: {limit//1024**3} GB')
                if shutil.disk_usage(UPLOADS).free < len(block)+256*1024**2:raise HTTPException(507,'Insufficient disk space')
                f.write(block)
        if size==0:raise HTTPException(400,'Empty file')
        # Validate only metadata before enqueue; no long inference in the HTTP request.
        # Validate normalized video inside the existing background worker.
        if mode=='full':
            key='full_'+sha(path)[:24]+'_norm1'
            target=UPLOADS/(key+ext)
            if target.exists():
                if sha(target)!=sha(path):raise ValueError('Upload fingerprint collision')
                path.unlink()
            else:path.replace(target)
            path=target
    except Exception as e:
        path.unlink(missing_ok=True)
        if isinstance(e,HTTPException):raise
        raise HTTPException(400,str(e))
    finally:video.file.close()
    name=Path(video.filename or 'video').name
    def work(progress):
        normalized=prepare_video(path,mode,key,UPLOADS,ensure_ffmpeg(DATA),lambda p:verified_video(p,mode=='quick'),progress)
        return analyse_with_auto_pitch(normalized,mode,key,name,progress)
    return submit(work)

# Assisted pitch calibration: retrieve a candidate from the saved original clip.
# Port of CricketVisionAI's observed-candidate checks, adapted to local result files.
from fastapi.responses import Response as PitchFrameResponse
from threading import Lock as PitchFrameLock
_pitch_frame_lock = PitchFrameLock()

@app.get('/api/pitch-frame/{dataset_id}/{event_id}')
def pitch_candidate_frame(dataset_id: str, event_id: str, frame: int):
    import csv, math, re
    import cv2
    if not all(re.fullmatch(r'[A-Za-z0-9_-]{1,128}', x) for x in (dataset_id, event_id)):
        raise HTTPException(400, 'Invalid dataset or delivery identifier')
    base = RESULTS / dataset_id
    folder = base / event_id
    # Only completed, published result files are accessible, never arbitrary paths.
    for path in (base, folder, base/'summary.json', folder/'points.csv', folder/'original.mp4'):
        if not path.resolve().is_relative_to(RESULTS.resolve()):
            raise HTTPException(400, 'Invalid result path')
    if not (base/'summary.json').is_file():
        raise HTTPException(404, 'Dataset unavailable')
    try:
        data = read_json(base/'summary.json')
        if data.get('id') != dataset_id:
            raise ValueError('Dataset identity mismatch')
        events = [e for e in data.get('events', []) if e.get('event') == event_id]
        if len(events) != 1:
            raise HTTPException(404, 'Delivery unavailable')
        e = events[0]
        candidates = e.get('bounce') or []
        if len(candidates) != 1 or e.get('top_frame') != frame or candidates[0].get('candidate_frame') != frame:
            raise HTTPException(409, 'Unique selected candidate unavailable')
        if e.get('asset') != f'{dataset_id}/{event_id}/':
            raise ValueError('Unexpected asset identity')
        c = candidates[0]
        w, h, fps = (float(data['video'][k]) for k in ('width','height','fps'))
        if not all(math.isfinite(v) and v > 0 for v in (w,h,fps)):
            raise ValueError('Invalid video dimensions or FPS')
        start = round(float(e['start'])*fps)
        count = int(e['frames'])
        local = frame - start
        if count <= 0 or not 0 <= local < count:
            raise ValueError('Candidate outside delivery interval')
        with (folder/'points.csv').open(encoding='utf-8-sig', newline='') as f:
            points = [p for p in csv.DictReader(f) if float(p['frame']) == frame]
        if len(points) != 1:
            raise ValueError('Candidate lacks a unique retained observation')
        x,y,px,py = (float(v) for v in (c['x'],c['y'],points[0]['x'],points[0]['y']))
        if not all(math.isfinite(v) for v in (x,y,px,py)) or not (0<=x<w and 0<=y<h and 0<=px<w and 0<=py<h) or math.hypot(x-px,y-py)>2:
            raise ValueError('Candidate does not match retained observation')
    except HTTPException:
        raise
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        raise HTTPException(409, f'Invalid or missing candidate evidence: {exc}')
    clip = folder/'original.mp4'
    if not clip.is_file():
        raise HTTPException(404, 'Original delivery clip unavailable')
    if not _pitch_frame_lock.acquire(blocking=False):
        raise HTTPException(429, 'Frame decoder busy; retry')
    cap = None
    try:
        cap = cv2.VideoCapture(str(clip))
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != count or abs(cap.get(cv2.CAP_PROP_FPS)-fps) > 0.05:
            raise HTTPException(409, 'Clip metadata does not match analysis')
        # Sequential decode avoids inaccurate random seeking in compressed clips.
        for _ in range(local + 1):
            ok, image = cap.read()
            if not ok:
                raise HTTPException(409, 'Could not decode requested frame')
        if image.shape[:2] != (int(h),int(w)) or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-(local+1)) > .5:
            raise HTTPException(409, 'Decoded frame does not match analysis')
        ok, encoded = cv2.imencode('.png', image)
        if not ok:
            raise HTTPException(500, 'Frame encoding failed')
        return PitchFrameResponse(encoded.tobytes(), media_type='image/png', headers={'Cache-Control':'private, no-store'})
    finally:
        if cap is not None:
            cap.release()
        _pitch_frame_lock.release()

# Read-only CricketVision camera display routes.
from camera_view import install_camera_routes
install_camera_routes(app, RESULTS)

from auto_pitch_workspace_api import register_auto_pitch
register_auto_pitch(app, ROOT, submit)


def analyse_with_auto_pitch(path, mode, key, name, progress):
    # Publish the original analysis first, then calibrate on that saved dataset.
    data = analyse(path, mode, key, name, progress)
    try:
        from fastapi import APIRouter
        progress('Automatic pitch mapping — checking saved calibration')
        # Reuse the existing registration and cache implementation. This private
        # router is never mounted. Its submit callback runs inline, so the current
        # single-worker job never waits on a second job in the same queue.
        router = APIRouter()
        def inline_submit(work):
            work(progress)
            return {'status': 'ready'}
        register_auto_pitch(router, ROOT, inline_submit)
        handlers = {method: route.endpoint for route in router.routes
                    if route.path == '/api/auto-pitch/{dataset_id}'
                    for method in route.methods}
        handlers['POST'](data['id'])
        result = handlers['GET'](data['id'])
        if result.get('status') != 'ready':
            raise RuntimeError('Automatic calibration result not available')
        report = result['report']
        passes = report['geometry_pass_candidates']
        tested = report['candidate_hypotheses_tested']
        stage = f'Completed — automatic pitch mapping: {passes}/{tested} conditional candidates; contact unverified'
    except Exception as exc:
        # Original analysis is already saved. Keep it usable and allow a retry
        # from Pitch Mapping instead of marking the video analysis as failed.
        traceback.print_exc()
        stage = 'Completed — automatic pitch mapping unavailable; retry in Pitch Mapping'
        print('Automatic pitch mapping warning:', str(exc), flush=True)

    # Experimental analysis runs only AFTER original analysis and pitch mapping.
    if mode == 'quick':
        try:
            from tfis_auto_service import run_auto_tfis
            outcome = run_auto_tfis(ROOT, data['id'], progress)
            stage += ' | TFIS V4: ' + outcome
        except Exception as exc:
            traceback.print_exc()
            print('Experimental TFIS V4 warning:', str(exc), flush=True)
            stage += ' | TFIS V4 unavailable (original results preserved)'
    return {**data, '_auto_pitch_stage': stage}


from tfis_view import register_tfis_view
register_tfis_view(app, ROOT)

app.mount('/media',StaticFiles(directory=RESULTS),name='media')
DIST=ROOT/'frontend'/'dist'
if DIST.is_dir():app.mount('/',StaticFiles(directory=DIST,html=True),name='frontend')
else:
    @app.get('/')
    def root():return {'message':'Backend ready. Run setup.bat to build the React frontend.'}

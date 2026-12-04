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
    return PaddleOCR(text_detection_model_name='PP-OCRv6_medium_det',text_recognition_model_name='PP-OCRv6_medium_rec',text_detection_model_dir=str(det),text_recognition_model_dir=str(rec),engine='transformers',device='cpu',use_doc_orientation_classify=False,use_doc_unwarping=False,use_textline_orientation=False)

def job_update(j,**kw):
    with LOCK:jobs[j].update(kw)

def run_job(j, fn):
    job_update(j,status='running',stage='Starting')
    def progress(s):job_update(j,stage=s)
    try:
        data=fn(progress);job_update(j,status='done',stage='Completed',result=data['id'],elapsed=round(time.time()-jobs[j]['started'],2))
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
    progress('Loading local ball and pitch weights');ball,pitch=yolo('ball'),yolo('pitch')
    score=None;unresolved=[]
    if mode=='quick':
        e='CLIP_01';seg=dict(event_id=e,refined_start_frame=0,refined_end_frame=info['frames'])
        progress('Ball / pitch inference and camera evidence')
        t,_=collect_window_evidence(path,dict(event_id=e,search_start=0.,search_end=info['duration']),ball,pitch,device='cpu',batch_size=4)
        progress('Native-frame ball inference')
        f,r=collect_native_evidence(path,seg,t,ball_model=ball,device='cpu',batch_size=4)
        progress('Tracking, hypothesis recovery, flight segmentation and bounce estimation')
        tr=run_trajectory_stage(f,r,fps=info['fps'],width=info['width'],height=info['height']);segments=pd.DataFrame([seg])
        label='Fresh CPU inference on a user-selected short delivery; wicket identity not established by OCR.'
    else:
        progress('Loading local OCR recognition models');ocr=ocr_engine();score_model=yolo('scorecard')
        cfg=read_json(DATA/'pipeline_config.json');fingerprint={p.name:sha(p) for p in (ROOT/'pipeline').glob('*.py')}
        import importlib.metadata as md
        identity=dict(source_hashes=fingerprint,model_hashes={n:sha(model_file(n)) for n in ('ball','pitch','scorecard')},ocr_hashes=read_json(DATA/'ocr_manifest.json'),packages={n:md.version(n) for n in ('torch','torchvision','transformers','paddleocr','ultralytics','numpy','pandas')})
        count=[0];total=__import__('math').ceil(info['duration']*2)
        def process(frame):
            count[0]+=1;progress(f'OCR — {count[0]} newly processed samples (about {total} total; resumed samples excluded)');return process_cricket_frame(frame,score_model,ocr,device='cpu')
        progress('Resumable full-match pipeline — CPU OCR may take hours')
        result=run_pipeline(path,DATA/'runs'/key,config=cfg,identity=identity,processor=process,ball_model=ball,pitch_model=pitch,device='cpu')
        score=result['score'];unresolved=result.get('unresolved_events',result.get('localization',{}).get('unresolved',[]));segments=result.get('delivery',{}).get('segments_df',pd.DataFrame(columns=['event_id','refined_start_frame','refined_end_frame']));tr=result.get('trajectory',dict(flight_candidates={},bounce_candidates={}))
        label='Fresh full-match CPU analysis; visual and independent validation pending.'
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
    return dict(status='ready',device='CPU',development=(DATA/'development.pkl').is_file(),models={n:(DATA/'models'/n/'best.pt').is_file() for n in ('ball','pitch','scorecard','pitch_keypoints')},ocr_weights=(DATA/'models/ocr/PP-OCRv6_medium_det_safetensors').is_dir() and (DATA/'models/ocr/PP-OCRv6_medium_rec_safetensors').is_dir(),ocr_package=importlib.util.find_spec('paddleocr') is not None,yolo_package=importlib.util.find_spec('ultralytics') is not None)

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
    if mode not in ('quick','full'):raise HTTPException(400,'Invalid analysis mode')
    ext=Path(video.filename or '').suffix.lower()
    if ext not in ('.mp4','.avi','.mov','.mkv','.webm'):raise HTTPException(400,'Unsupported video extension')
    key=mode+'_'+uuid.uuid4().hex[:12];path=UPLOADS/(key+ext);size=0
    try:
        with path.open('wb') as f:
            while True:
                block=video.file.read(1024**2)
                if not block:break
                size+=len(block)
                if size>1024**3:raise HTTPException(413,'Maximum upload: 1 GB')
                f.write(block)
        if size==0:raise HTTPException(400,'Empty file')
        # Validate only metadata before enqueue; no long inference in the HTTP request.
        verified_video(path,mode=='quick')
        if mode=='full':
            key='full_'+sha(path)[:24]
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
    return submit(lambda progress:analyse(path,mode,key,Path(video.filename or 'video').name,progress))

app.mount('/media',StaticFiles(directory=RESULTS),name='media')
DIST=ROOT/'frontend'/'dist'
if DIST.is_dir():app.mount('/',StaticFiles(directory=DIST,html=True),name='frontend')
else:
    @app.get('/')
    def root():return {'message':'Backend ready. Run setup.bat to build the React frontend.'}

"""Run experimental TFIS V4 for a saved short single delivery; original data is read-only."""
import csv
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def run_auto_tfis(root, dataset, progress):
    root = Path(root).resolve()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', dataset):
        raise ValueError('Invalid dataset ID')
    base = root / 'data/results' / dataset
    summary = json.loads((base/'summary.json').read_text(encoding='utf-8-sig'))
    events = summary['events']
    if summary['id'] != dataset or len(events) != 1:
        return 'skipped (requires one delivery)'
    event = events[0]
    if not re.fullmatch(r'[A-Za-z0-9_-]+',event['event']) or not 1 <= int(event['frames']) <= 480:
        return 'skipped (unsupported clip)'
    with (base/event['event']/'points.csv').open(encoding='utf-8-sig',newline='') as f:
        frames = [int(p['frame']) for p in csv.DictReader(f)]
    if not frames or max(frames)-min(frames)+1 > 180:
        return 'skipped (empty or over 180-frame retained span)'
    from tfis_view import load_comparison
    cached = load_comparison(root,dataset,event['event'])
    if cached['status']=='ready':
        return 'cached '+cached['decision']['status']
    scripts = Path(__file__).resolve().parent/'tfis_v4_experimental'
    config = json.loads((scripts/'config.json').read_text(encoding='utf-8'))
    pose = Path(config['pose_model'])
    if not pose.is_file():
        raise FileNotFoundError('Configured human pose model is missing: '+str(pose))
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    work = root/'data/tfis_v4_automatic_work'/stamp
    work.mkdir(parents=True,exist_ok=False)
    phase,tail = work/'phase',work/'tail'
    output = root/'data/tfis_v4_pilot'/stamp
    def execute(stage,script,args,timeout):
        progress('Experimental TFIS V4 — '+stage)
        with (work/(script+'.log')).open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,str(scripts/script),*map(str,args)],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=timeout)
    args = ['--dataset',dataset,'--phase','--pose-model',pose,'--out',phase]
    # Native audit stores decoded frames in memory; cap it on CPU laptops.
    ball = root/'data/models/ball/best.pt'
    native = int(event['frames']) <= 180 and ball.is_file()
    if native: args += ['--ball-model',ball]
    execute('camera alignment and human pose','camera_v4_pilot.py',args,900)
    phase_report=phase/'report.json'
    fusion=['--dataset',dataset,'--phase-report',phase_report,'--out',output]
    if native:
        try:
            execute('native tail diagnostics','trajectory_tail_recovery_pilot.py',['--dataset',dataset,'--phase-report',phase_report,'--native-report',phase_report,'--out',tail],180)
            fusion += ['--tail-report',tail/'report.json']
        except (OSError,subprocess.SubprocessError) as exc:
            print('Optional TFIS tail diagnostics unavailable:',exc,flush=True)
    execute('flight and bounce-motion evidence','tfis_v4_pilot.py',fusion,300)
    result = load_comparison(root,dataset,event['event'])
    if result['status'] != 'ready':
        raise ValueError('TFIS report did not pass comparison validation: '+str(result))
    return result['decision']['status']

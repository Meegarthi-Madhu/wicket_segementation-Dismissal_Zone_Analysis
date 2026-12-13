"""Experimental geometry-only workspace, separate from original analysis results."""
from pathlib import Path
import hashlib, json, re, shutil, tempfile
from fastapi import HTTPException
from fastapi.responses import FileResponse
from automatic_pitch_candidate_audit import audit
from automatic_pitch_geometry_pilot import json_default
from virtual_pitch_fallback import augment


def register_auto_pitch(app, root, submit):
    root=Path(root)
    cache=root/'data'/'automatic_pitch_workspace'
    results=root/'data'/'results'
    def ident(s):
        if not isinstance(s,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}',s):
            raise HTTPException(400,'Invalid identifier')
        return s
    def fingerprint(dataset, legacy=False):
        ident(dataset)
        folder=results/dataset
        summary=folder/'summary.json'
        if not summary.is_file(): raise HTTPException(404,'Dataset unavailable')
        h=hashlib.sha256()
        raw=summary.read_bytes(); h.update(raw)
        d=json.loads(raw.decode('utf-8-sig'))
        if d.get('id')!=dataset: raise HTTPException(409,'Dataset identity mismatch')
        for name in ('automatic_pitch_geometry_pilot.py','automatic_pitch_candidate_audit.py','auto_pitch_workspace_api.py'):
            source=Path(__file__).parent/name
            if legacy and name=='auto_pitch_workspace_api.py':source=root/'data'/'pitch_integration_backups'/'legacy_auto_pitch_workspace_api.py.bak'
            h.update(source.read_bytes())
        if not legacy:
            for name in ('virtual_pitch_mapper_v1.py','virtual_pitch_fallback.py'):
                h.update((Path(__file__).parent/name).read_bytes())
        for e in d['events']:
            event=ident(e['event']); h.update(event.encode())
            if not e.get('bounce'): continue
            for name in ('original.mp4','points.csv'):
                p=folder/event/name; h.update(name.encode())
                if not p.is_file(): h.update(b'MISSING'); continue
                with p.open('rb') as f:
                    for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
        return h.hexdigest()
    def load(dataset):
        fp=fingerprint(dataset); folder=cache/dataset/fp
        p=folder/'report.json'
        if not p.is_file():return fp,folder,None
        r=json.loads(p.read_text(encoding='utf-8'))
        if r.get('input_fingerprint')!=fp or r.get('dataset')!=dataset: raise HTTPException(409,'Stored calibration identity mismatch')
        return fp,folder,r
    def compact(r):
        fields=('event_id','original_rank','original_candidate_frame','original_candidate_count','projection_accepted','reason','conditional_lateral_m','conditional_distance_from_far_stumps_m','accepted_references','reference_spread_m','status')
        return {**{k:r[k] for k in ('dataset','input_fingerprint','events_tested','candidate_hypotheses_tested','geometry_pass_candidates','events_with_geometry_pass','selected_bounces','verified_physical_positions')},'reports':[{**{k:x.get(k) for k in fields},'has_image':bool(x.get('image'))} for x in r['reports']]}
    @app.get('/api/auto-pitch/{dataset_id}')
    def auto_pitch_get(dataset_id:str):
        fp,_,r=load(dataset_id)
        return {'status':'ready','report':compact(r)} if r else {'status':'not_run','input_fingerprint':fp}
    @app.post('/api/auto-pitch/{dataset_id}')
    def auto_pitch_run(dataset_id:str):
        fp,folder,r=load(dataset_id)
        if r:return {'status':'ready','report':compact(r)}
        def work(progress):
            current,_,existing=load(dataset_id)
            if current!=fp:raise RuntimeError('Dataset changed before calibration. Run again.')
            if existing:return {'id':dataset_id}
            folder.parent.mkdir(parents=True,exist_ok=True)
            temp=Path(tempfile.mkdtemp(prefix='pending-',dir=folder.parent)); output=temp/'audit'
            try:
                progress('Automatic pitch geometry — evaluating candidate frames')
                # Reuse the old direct audit only if its original input fingerprint
                # exactly matches the current summary, clips, points and old code.
                old=cache/dataset_id/fingerprint(dataset_id,legacy=True)
                previous=old/'report.json'
                report=None
                if previous.is_file():
                    candidate=json.loads(previous.read_text(encoding='utf-8'))
                    if candidate.get('dataset')==dataset_id and candidate.get('input_fingerprint')==old.name:
                        shutil.copytree(old,output)
                        report=candidate
                if report is None:report=audit(root,dataset_id,output=output,progress=progress)
                report=augment(root,dataset_id,report,output,progress=progress)
                if fingerprint(dataset_id)!=fp:raise RuntimeError('Dataset changed during calibration; result not published.')
                report['input_fingerprint']=fp
                (output/'report.json').write_text(json.dumps(report,indent=2,default=json_default),encoding='utf-8')
                output.rename(folder)
                return {'id':dataset_id}
            finally:shutil.rmtree(temp,ignore_errors=True)
        return submit(work)
    @app.get('/api/auto-pitch/{dataset_id}/evidence')
    def auto_pitch_evidence(dataset_id:str):
        _,folder,r=load(dataset_id)
        if r is None:raise HTTPException(404,'Run automatic mapping first')
        return FileResponse(folder/'report.json',filename=f'{dataset_id}_automatic_pitch_evidence.json')
    @app.get('/api/auto-pitch/{dataset_id}/image/{event_id}/{rank}/{frame}')
    def auto_pitch_image(dataset_id:str,event_id:str,rank:int,frame:int):
        ident(event_id);_,folder,r=load(dataset_id)
        if r is None:raise HTTPException(404,'Calibration unavailable')
        row=next((x for x in r['reports'] if x['event_id']==event_id and x['original_rank']==rank and x['original_candidate_frame']==frame and x['projection_accepted'] and x.get('image')),None)
        if row is None:raise HTTPException(404,'No accepted image for candidate')
        p=folder/event_id/f'rank_{rank}_frame_{frame}'/f'{event_id}_calibration.jpg'
        if not p.is_file():raise HTTPException(404,'Calibration image unavailable')
        return FileResponse(p,media_type='image/jpeg',headers={'Cache-Control':'no-store'})

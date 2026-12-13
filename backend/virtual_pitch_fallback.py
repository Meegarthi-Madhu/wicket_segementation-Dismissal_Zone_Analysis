"""Additive geometry-only fallback. Existing accepted rows stay byte-for-byte unchanged.
No mutation of trajectory data, original rank or ground-contact verification.
"""
import copy, csv, json, math
from pathlib import Path
import cv2
import numpy as np
import virtual_pitch_mapper_v1 as virtual

FIELDS=['event_id','original_rank','original_candidate_frame','original_candidate_count','projection_accepted','reason','conditional_lateral_m','conditional_distance_from_far_stumps_m','accepted_references','image','status']

def augment(root,dataset,report,output,progress=None):
    cv2.setNumThreads(2)
    root=Path(root)/'data'/'results'/dataset; output=Path(output)
    summary=json.loads((root/'summary.json').read_text(encoding='utf-8-sig'))
    if summary.get('id')!=dataset or report.get('dataset')!=dataset:raise ValueError('Dataset identity mismatch')
    merged=copy.deepcopy(report); info=summary['video']; events={e['event']:e for e in summary['events']}
    # The pilot's search bounds were tested only for this source resolution.
    if (info['width'],info['height'])!=(1280,720):
        merged['virtual_pitch_fallback']='Unsupported source resolution; direct mapping retained';return merged
    if any(e['asset']!=f'{dataset}/{e["event"]}/' for e in events.values()):raise ValueError('Asset identity mismatch')
    if not any(r.get('projection_accepted') for r in merged['reports']):
        merged['virtual_pitch_fallback']='No usable direct reference; direct mapping retained';return merged
    if progress:progress('Estimating additional pitch locations')
    (output/'reference_bank').mkdir(exist_ok=True)
    try:bank,baseline=virtual.build_bank(root,summary,report,output)
    except (ValueError,OSError,KeyError,TypeError,cv2.error) as ex:
        merged['virtual_pitch_fallback']='Reference bank unavailable: '+str(ex);return merged
    if len(bank)<2:
        merged['virtual_pitch_fallback']='Insufficient reference frames; direct mapping retained';return merged
    already={r['event_id'] for r in report['reports'] if r.get('projection_accepted')}
    extra=0
    for row in merged['reports']:
        eid=row['event_id']; rank=row['original_rank']; frame=row['original_candidate_frame']
        if eid in already:continue
        e=events[eid]; b=next((b for b in e.get('bounce',[]) if b['rank']==rank and b['candidate_frame']==frame),None)
        if b is None:continue
        if progress:progress(f'Estimating pitch locations — {eid}')
        try:
            virtual.point_check(root,e,b); p=np.float32([b['x'],b['y']]); local=frame-round(e['start']*info['fps'])
            if not np.isfinite(p).all() or not (0<=p[0]<info['width'] and 0<=p[1]<info['height']):raise ValueError('Invalid candidate position')
            im=virtual.read_frame(root,e,local,info)
            if b.get('possible_near_repeat') or (local>0 and virtual.near_repeat(im,virtual.read_frame(root,e,local-1,info))):
                row['virtual_pitch_evidence']={'accepted':False,'reason':'Near-repeat timing; withheld'};continue
            fit=virtual.fit(im,bank,eid); row['virtual_pitch_evidence']=fit
            if not fit['accepted']:continue
            q=np.float32(fit['polygon']); v=virtual.metric(q,p)
            if not np.isfinite(v).all() or not (-1.32<=v[0]<=1.32 and 1.22<=v[1]<=18.90):
                row['virtual_pitch_evidence']['projection_reason']='Outside supported crease rectangle';continue
            # Keep the direct rejection and its evidence in the row, but publish
            # the conditional fallback using the existing API response schema.
            sub=output/eid/f'rank_{rank}_frame_{frame}';sub.mkdir(parents=True,exist_ok=True)
            path=sub/f'{eid}_calibration.jpg';virtual.overlay(im,fit,path,f'{eid} | estimated candidate position',p)
            if not path.is_file():raise OSError('Could not save geometry overlay')
            row.update(direct_geometry_reason=row.get('reason'),projection_accepted=True,reason=fit['reason'],conditional_lateral_m=float(v[0]),conditional_distance_from_far_stumps_m=float(v[1]),accepted_references=fit['support_frames'],reference_spread_m=None,image=str(path.relative_to(output)),status='Geometry-only candidate hypothesis; not selected or verified',candidate_selection='none',calibration_verified=False,ground_contact_verified=False,mapping_method='virtual_pitch_v1')
            extra+=1
        except (OSError,ValueError,KeyError,TypeError,cv2.error,np.linalg.LinAlgError) as ex:
            row['virtual_pitch_evidence']={'accepted':False,'reason':str(ex)}
    counts={e:0 for e in events}
    for r in merged['reports']:
        if r.get('projection_accepted'):counts[r['event_id']]+=1
    for e in merged['event_summary']:
        e['geometry_pass_count']=counts[e['event_id']]
    merged.update(geometry_pass_candidates=sum(counts.values()),events_with_geometry_pass=sum(x>0 for x in counts.values()),selected_bounces=0,verified_physical_positions=0,virtual_pitch_fallback={'reference_frames':len(bank),'additional_candidate_projections':extra,'additional_deliveries':sum(n>0 and e not in already for e,n in counts.items())},publication='Conditional geometry only. Original trajectories and ranks unchanged; no ground contact verified.')
    with (output/'candidate_geometry.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore');w.writeheader();w.writerows(merged['reports'])
    print('Hybrid geometry:',merged['events_with_geometry_pass'],'/',merged['events_tested'],'deliveries;',extra,'new candidate projections',flush=True)
    return merged

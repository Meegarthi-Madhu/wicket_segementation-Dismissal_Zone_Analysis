"""Count-based image-plane maps; experimental metric positions kept separate.
No model inference, smoothing, interpolation, or physical calibration.
"""
from pathlib import Path
import json, re
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle

W,H,NX,NY=1280,720,20,12

def safe_id(v):
    v=str(v)
    if not re.fullmatch(r'[A-Za-z0-9_-]+',v): raise ValueError('Invalid identifier: '+v)
    return v

def hist(points):
    xy=np.asarray([(float(p['x']),float(p['y'])) for p in points],dtype=float).reshape(-1,2)
    if not np.isfinite(xy).all() or (xy<0).any() or (xy[:,0]>=W).any() or (xy[:,1]>=H).any():
        raise ValueError('Nonfinite or out-of-image coordinate')
    out=np.histogram2d(xy[:,1],xy[:,0],bins=(NY,NX),range=((0,H),(0,W)))[0].astype(int)
    assert out.sum()==len(points)
    return out

def count_map(a,path,title,unit,vmax):
    fig=Figure(figsize=(9.1,5.8),layout='constrained',facecolor='#f7fafc'); FigureCanvasAgg(fig)
    ax=fig.add_subplot(111); ax.set_facecolor('#15223b')
    im=ax.imshow(a,extent=(0,W,H,0),origin='upper',cmap='inferno',interpolation='nearest',vmin=0,vmax=max(1,int(vmax)),aspect='equal')
    ax.set(xlabel='Image x (pixels)',ylabel='Image y (pixels)',title=title+'\nImage plane • not a physical pitch map')
    fig.colorbar(im,ax=ax,label=unit)
    if not a.any(): ax.text(.5,.5,'No supported observations',transform=ax.transAxes,ha='center',color='white')
    fig.savefig(path,dpi=150)

def scatter_bounce(rows,path):
    fig=Figure(figsize=(9.1,5.8),layout='constrained'); FigureCanvasAgg(fig);ax=fig.add_subplot(111)
    for rank in sorted({r['rank'] for r in rows}):
        rr=[r for r in rows if r['rank']==rank];ax.scatter([r['x'] for r in rr],[r['y'] for r in rr],s=65 if rank==1 else 36,marker='o' if rank==1 else 'x',label=f'Rank {rank} ({len(rr)})',alpha=.85)
    if rows: ax.legend(loc='upper right')
    else: ax.text(.5,.5,'No candidates',transform=ax.transAxes,ha='center')
    ax.set(xlim=(0,W),ylim=(H,0),xlabel='Image x (pixels)',ylabel='Image y (pixels)',title='Ranked bounce candidates • image coordinates\nDirection-change estimates, not confirmed ground contact');ax.set_aspect('equal');ax.grid(alpha=.2)
    fig.savefig(path,dpi=150)

def metric_plot(spatial,path):
    valid=spatial.dropna(subset=['lateral_m','distance_from_striker_m']).copy()
    if not np.isfinite(valid[['lateral_m','distance_from_striker_m']].to_numpy(dtype=float)).all():raise ValueError('Nonfinite metric estimate')
    if 'physical_contact_verified' not in spatial or spatial['physical_contact_verified'].isna().any() or spatial['physical_contact_verified'].astype(bool).any():raise ValueError('This experimental view expects unverified estimates')
    fig=Figure(figsize=(6.4,8.5),layout='constrained');FigureCanvasAgg(fig);ax=fig.add_subplot(111)
    L,PW=20.1168,3.048
    ax.add_patch(Rectangle((-PW/2,0),PW,L,facecolor='#d0b98c',edgecolor='#78634b'))
    for y in [1.2192,L-1.2192]:ax.plot([-PW/2,PW/2],[y,y],color='white',lw=2)
    ax.axvline(0,ls='--',color='#82735a',lw=1)
    for r in valid.to_dict('records'):
        x,y=r['lateral_m'],r['distance_from_striker_m'];ax.scatter(x,y,s=85,c='#cf4f22',edgecolors='black',zorder=3);ax.annotate(r['event_id'],(x,y),xytext=(8,5),textcoords='offset points',fontsize=9)
    xs=valid['lateral_m'].tolist();ys=valid['distance_from_striker_m'].tolist()
    ax.set(xlim=(min([-2.6]+[x-.4 for x in xs]),max([2.6]+[x+.4 for x in xs])),ylim=(max([L+1]+[y+.4 for y in ys]),min([-1]+[y-.4 for y in ys])),xlabel='Lateral (m; camera left/right)',ylabel='Distance from striker stumps (m)',title=f'Experimental manual-assisted locations\n{len(valid)}/{len(spatial)} provisional • 0 physically verified')
    ax.set_aspect('equal');ax.grid(alpha=.15);fig.savefig(path,dpi=150)
    return len(valid)

def generate_heatmaps(dataset,root,selected=None):
    """Dataset schema matches Phase63 library. All plots and tables are portable."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    ids=[safe_id(v) for v in dataset['segments']['event_id']]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate event IDs')
    if selected is not None:
        selected=list(selected)
        if len(selected)!=len(set(selected)) or not set(selected)<=set(ids):raise ValueError('Invalid event selection')
        ids=[e for e in ids if e in selected]
    if not ids:raise ValueError('No selected deliveries')
    segs=dataset['segments'].set_index('event_id');tr=dataset['trajectory']; matrices={};pointrows=[];bouncerows=[];summary=[]
    for e in ids:
        s=segs.loc[e];lo,hi=int(s.refined_start_frame),int(s.refined_end_frame)
        p=sorted(tr['flight_candidates'].get(e,[]),key=lambda r:int(r['frame']));b=sorted(tr['bounce_candidates'].get(e,[]),key=lambda r:int(r['rank']))
        frames=[int(r['frame']) for r in p];lookup=dict(zip(frames,p))
        if len(frames)!=len(set(frames)) or any(not lo<=f<hi for f in frames):raise ValueError('Invalid flight frames: '+e)
        if [int(r['rank']) for r in b]!=list(range(1,len(b)+1)):raise ValueError('Invalid candidate ranks: '+e)
        for r in b:
            f=int(r['candidate_frame']);q=lookup.get(f)
            if q is None or not np.allclose([r['x'],r['y']],[q['x'],q['y']],rtol=0,atol=1e-6):raise ValueError('Candidate not in retained flight: '+e)
        matrices[e]=hist(p);hist(b)
        pointrows.extend({**r,'event_id':e} for r in p);bouncerows.extend({**r,'event_id':e} for r in b)
        summary.append(dict(event_id=e,flight_observations=len(p),occupied_bins=int((matrices[e]>0).sum()),ranked_candidates=len(b),top_candidate=int(bool(b))))
    combined=sum(matrices.values());frequency=sum((m>0).astype(int) for m in matrices.values());tops=[r for r in bouncerows if int(r['rank'])==1];top_hist=hist(tops)
    vmax=max(int(m.max()) for m in matrices.values())
    for e,m in matrices.items():count_map(m,root/f'{e}_flight.png',f'{e} — {m.sum()} flight observations','Observations / 64 × 60 px bin (shared individual scale)',vmax)
    count_map(combined,root/'all_flight.png',f'Pooled flight observations — {combined.sum()} points / {len(ids)} deliveries','Observations / 64 × 60 px bin',combined.max())
    count_map(frequency,root/'delivery_frequency.png',f'Delivery frequency — {len(ids)} selected deliveries','Distinct deliveries per bin',len(ids))
    count_map(top_hist,root/'top_bounce.png',f'Top-ranked bounce candidates — {len(tops)}/{len(ids)} deliveries','Candidates / 64 × 60 px bin',top_hist.max())
    scatter_bounce(bouncerows,root/'ranked_bounce.png')
    grid=[]
    for label,m in [('all_flight',combined),('delivery_frequency',frequency),('top_bounce',top_hist)]+list(matrices.items()):
        grid.extend(dict(map=label,row=y,col=x,x_min=x*64,x_max=(x+1)*64,y_min=y*60,y_max=(y+1)*60,count=int(m[y,x])) for y in range(NY) for x in range(NX))
    pd.DataFrame(grid).to_csv(root/'heatmap_bins.csv',index=False)
    pd.DataFrame(pointrows,columns=list(dict.fromkeys(['event_id','frame','time','x','y','confidence','origin']+[k for r in pointrows for k in r]))).to_csv(root/'flight_points.csv',index=False)
    pd.DataFrame(bouncerows,columns=list(dict.fromkeys(['event_id','rank','candidate_frame','x','y']+[k for r in bouncerows for k in r]))).to_csv(root/'bounce_candidates.csv',index=False)
    pd.DataFrame(summary).to_csv(root/'event_summary.csv',index=False)
    nmetric=None
    if dataset.get('spatial') is not None:
        spatial=dataset['spatial'];spatial=spatial[spatial.event_id.isin(ids)].copy()
        nmetric=metric_plot(spatial,root/'provisional_spatial.png');spatial.to_csv(root/'spatial_feasibility.csv',index=False)
    assert combined.sum()==len(pointrows) and top_hist.sum()==len(tops) and frequency.max()<=len(ids)
    manifest=dict(schema='cricket-heatmap-v2',dataset_id=safe_id(dataset['id']),dataset_name=dataset['name'],mode=dataset['mode'],events=ids,flight_observations=len(pointrows),ranked_bounce_candidates=len(bouncerows),top_bounce_candidates=len(tops),provisional_metric_locations=nmetric,physically_verified_locations=0 if nmetric is not None else None,bin_width_px=64,bin_height_px=60,individual_scale_max=max(1,vmax),coordinate_system='raw image pixels; camera views not registered',maps=['all_flight.png','delivery_frequency.png','top_bounce.png','ranked_bounce.png']+(['provisional_spatial.png'] if nmetric is not None else []),limitations='No interpolation, smoothing, camera registration, ground-contact verification or dismissal probability inference. Metric scatter is manual-assisted and experimental.')
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest,pd.DataFrame(summary)

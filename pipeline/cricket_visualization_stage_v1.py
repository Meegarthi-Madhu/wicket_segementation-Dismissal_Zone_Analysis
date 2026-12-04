"""Presentation layer: observed image-plane paths, counted bins, and separate provisional metric scatter.
No inference, interpolation, physical calibration or ground truth is introduced here.
"""
from pathlib import Path
import json, html, subprocess, shutil, math
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def ordered_points(points, a, b):
    out=[]
    for p in sorted(points,key=lambda p:int(p['frame'])):
        f=int(p['frame']); x=float(p['x']); y=float(p['y'])
        if not a<=f<b or not (math.isfinite(x) and math.isfinite(y) and 0<=x<1280 and 0<=y<720):
            raise ValueError('Out-of-range trajectory observation')
        out.append(p)
    if len({int(p['frame']) for p in out})!=len(out): raise ValueError('Duplicate trajectory frames')
    return out


def render_delivery(source, segment, points, candidates, output):
    """Render a progressive trail over original native frames. Gaps are dots, not invented detections."""
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    a,b=int(segment['refined_start_frame']),int(segment['refined_end_frame'])
    pts=ordered_points(points,a,b); lookup={int(p['frame']):p for p in pts}
    bounces={int(p['candidate_frame']):p for p in candidates}
    if not set(bounces).issubset(lookup): raise ValueError('Candidate not in displayed flight')
    cap=cv2.VideoCapture(str(source)); writer=None; temp=output.with_suffix('.raw.mp4')
    try:
        if not cap.isOpened(): raise ValueError('Video unavailable')
        fps=float(cap.get(cv2.CAP_PROP_FPS)); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not 0<=a<b<=count or fps<=0: raise ValueError('Invalid segment')
        if not cap.set(cv2.CAP_PROP_POS_FRAMES,a): raise RuntimeError('Cannot seek')
        writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1280,720))
        if not writer.isOpened(): raise RuntimeError('Video writer failed')
        history=[]
        for f in range(a,b):
            ok,im=cap.read()
            if not ok or im.shape[:2]!=(720,1280): raise RuntimeError(f'Decode/resolution error at {f}')
            if f in lookup: history.append(lookup[f])
            for p,q in zip(history,history[1:]):
                if int(q['frame'])-int(p['frame'])==1:
                    cv2.line(im,(round(p['x']),round(p['y'])),(round(q['x']),round(q['y'])),(45,240,255),3,cv2.LINE_AA)
            for p in history:
                pt=(round(p['x']),round(p['y'])); cv2.circle(im,pt,4,(45,240,255),-1,cv2.LINE_AA)
                if int(p['frame']) in bounces:
                    rank=int(bounces[int(p['frame'])]['rank']); cv2.circle(im,pt,11,(0,125,255) if rank==1 else (255,200,70),2,cv2.LINE_AA)
                    cv2.putText(im,f'B{rank}',(pt[0]+12,pt[1]-8),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2,cv2.LINE_AA)
            if f in lookup:
                p=lookup[f];cv2.circle(im,(round(p['x']),round(p['y'])),9,(80,255,80),2,cv2.LINE_AA)
            cv2.rectangle(im,(0,0),(1280,65),(22,27,35),-1)
            cv2.putText(im,f"{segment['event_id']} | Frame {f} | Observations {len(history)}/{len(pts)}",(16,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
            cv2.putText(im,'Yellow: observed trail | Green: current | B1/B2/B3: ranked bounce candidates',(16,50),cv2.FONT_HERSHEY_SIMPLEX,.54,(220,225,235),1,cv2.LINE_AA)
            writer.write(im)
    finally:
        cap.release()
        if writer is not None: writer.release()
    ff=shutil.which('ffmpeg')
    if not ff: raise RuntimeError('ffmpeg is needed for browser-compatible H.264 video')
    subprocess.run([ff,'-hide_banner','-loglevel','error','-y','-i',str(temp),'-an','-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],check=True)
    temp.unlink(); return output


def save_path_plot(points,candidates,path):
    fig,ax=plt.subplots(figsize=(9,5.4),layout='constrained')
    if points:
        x=[p['x'] for p in points];y=[p['y'] for p in points]
        for p,q in zip(points,points[1:]):
            ax.plot([p['x'],q['x']],[p['y'],q['y']],color='#6b7280',lw=1.4,ls='-' if q['frame']-p['frame']==1 else '--',alpha=.75)
        sc=ax.scatter(x,y,c=[p['frame'] for p in points],cmap='viridis',s=35,zorder=3)
        fig.colorbar(sc,ax=ax,label='Source frame index')
        for p in candidates:
            ax.scatter(p['x'],p['y'],s=125,facecolors='none',edgecolors='#e66101',linewidth=2,zorder=4)
            ax.annotate(f"B{p['rank']}",(p['x'],p['y']),xytext=(7,-8),textcoords='offset points',fontsize=10)
    else: ax.text(.5,.5,'No supported flight — unresolved',transform=ax.transAxes,ha='center')
    ax.set(xlim=(0,1280),ylim=(720,0),xlabel='Image x (px)',ylabel='Image y (px)',title='Observed flight path • dashed = gap between detections')
    ax.set_aspect('equal');ax.grid(alpha=.15);fig.savefig(path,dpi=145);plt.close(fig)


def save_heatmap(points,path,title):
    xy=np.array([[p['x'],p['y']] for p in points],dtype=float).reshape(-1,2)
    hist,_,_=np.histogram2d(xy[:,1],xy[:,0],bins=(12,20),range=((0,720),(0,1280)))
    fig,ax=plt.subplots(figsize=(9,5.4),layout='constrained')
    img=ax.imshow(hist,extent=(0,1280,720,0),origin='upper',cmap='magma',interpolation='nearest',vmin=0,vmax=max(1,hist.max()))
    fig.colorbar(img,ax=ax,label='Observed count per 64 × 60 px bin')
    ax.set(xlabel='Image x (px)',ylabel='Image y (px)',title=f'{title}\n{int(hist.sum())} observations • not physical pitch coordinates')
    if not len(points): ax.text(.5,.5,'No supported observations',transform=ax.transAxes,ha='center',color='white')
    fig.savefig(path,dpi=145);plt.close(fig)
    return int(hist.sum())


def save_spatial(spatial,path):
    fig,ax=plt.subplots(figsize=(5.5,8),layout='constrained')
    L,W=20.1168,3.048
    ax.add_patch(Rectangle((-W/2,0),W,L,facecolor='#c5ad83',edgecolor='#78634b'))
    for y in [1.2192,L-1.2192]: ax.plot([-W/2,W/2],[y,y],color='white',lw=2)
    valid=spatial.dropna(subset=['lateral_m','distance_from_striker_m'])
    for r in valid.to_dict('records'):
        x,y=r['lateral_m'],r['distance_from_striker_m'];ax.scatter(x,y,c='#e66101',edgecolor='black',s=75,zorder=3)
        ax.annotate(r['event_id'],(x,y),xytext=(6,6),textcoords='offset points',fontsize=9)
    ax.set(xlim=(-2.7,2.7),ylim=(L+1,-1),xlabel='Lateral position (m)',ylabel='From striker stumps (m)',title=f'Provisional manual-assisted positions\n{len(valid)} estimates / {len(spatial)} events; 0 physically verified')
    ax.set_aspect('equal');fig.savefig(path,dpi=145);plt.close(fig)


def event_assets(dataset,event,root):
    seg=dataset['segments'].loc[lambda d:d.event_id==event].iloc[0].to_dict()
    pts=dataset['trajectory']['flight_candidates'].get(event,[]); b=dataset['trajectory']['bounce_candidates'].get(event,[])
    a,z=int(seg['refined_start_frame']),int(seg['refined_end_frame']);pts=ordered_points(pts,a,z)
    folder=Path(root)/dataset['id']/event;folder.mkdir(parents=True,exist_ok=True)
    # Unique run directory chosen by caller; regenerate as needed to avoid stale output.
    render_delivery(dataset['source'],seg,pts,b,folder/'trajectory.mp4')
    save_path_plot(pts,b,folder/'path.png');save_heatmap(pts,folder/'heatmap.png','Flight observation density')
    pd.DataFrame(pts,columns=['frame','time','x','y','confidence','origin']).to_csv(folder/'points.csv',index=False)
    pd.DataFrame(b).to_csv(folder/'bounce_candidates.csv',index=False)
    return dict(event=event,folder=str(folder),frames=z-a,flight_points=len(pts),bounce_candidates=len(b),top_frame=int(b[0]['candidate_frame']) if b else None)


def write_site(library,root):
    """Generate a portable browser dashboard. Assets are relative to index.html; no backend required to view."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True);payload=[]
    for d in library.values():
        base=root/d['id'];base.mkdir(exist_ok=True)
        events=[]
        for e in d['segments'].event_id.tolist():
            print('Rendering',d['id'],e,flush=True)
            rec=event_assets(d,e,root);rec.pop('folder');rec['asset']=f"{d['id']}/{e}/";events.append(rec)
        all_pts=[p for e in d['segments'].event_id for p in d['trajectory']['flight_candidates'].get(e,[])]
        tops=[b[0] for e,b in d['trajectory']['bounce_candidates'].items() if b and e in set(d['segments'].event_id)]
        save_heatmap(all_pts,base/'all_flight.png','All selected delivery flight observations')
        save_heatmap(tops,base/'all_bounce.png','Top-ranked bounce candidate distribution')
        has_spatial=d.get('spatial') is not None
        if has_spatial: save_spatial(d['spatial'],base/'spatial.png')
        payload.append(dict(id=d['id'],name=d['name'],mode=d['mode'],events=events,spatial=has_spatial))
    encoded=json.dumps(payload,ensure_ascii=False).replace('<','\\u003c')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Cricket Analytics Studio</title><style>
    *{box-sizing:border-box}body{margin:0;font:16px system-ui,sans-serif;color:#12243b;background:#f4f7fa}header{background:#12324b;color:white;padding:24px max(4%,16px)}h1{margin:0;font-size:27px}header p{margin:7px 0 0;color:#c6d9e5}main{max-width:1250px;margin:auto;padding:24px}.controls,.panel{background:white;border:1px solid #dbe3ea;border-radius:12px;padding:18px;margin-bottom:18px}label{display:block;font-size:13px;font-weight:700;color:#4b6175;margin:8px 0}select{width:100%;font:inherit;padding:10px;border:1px solid #c4d1db;border-radius:6px;background:white}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:15px 0}.stat{background:#edf5f5;border-radius:8px;padding:12px;font-size:13px}.stat b{display:block;font-size:23px;color:#0f605e;margin-top:5px}video,img{width:100%;border-radius:7px;display:block}h2{font-size:18px;margin:0 0 12px}p.note{font-size:13px;color:#506479;line-height:1.5}a{color:#12615d}footer{color:#506479;padding:12px;font-size:13px}@media(max-width:800px){.grid{grid-template-columns:1fr}.stats{grid-template-columns:1fr 1fr}}
    </style><header><h1>Cricket Analytics Studio</h1><p>Delivery playback · observed trajectories · bounce candidates · density maps</p></header><main><section class="controls"><div class="grid"><div><label for="dataset">SELECT VIDEO</label><select id="dataset"></select></div><div><label for="event">SELECT DELIVERY</label><select id="event"></select></div></div><p class="note" id="mode"></p><div class="stats" id="stats"></div></section><section class="panel"><h2>Annotated video</h2><video id="video" controls playsinline preload="metadata"></video><p class="note">Yellow dots are observed positions; only consecutive observations are joined in the video. Orange B1 marks the top-ranked candidate. Trails are in raw image coordinates, not camera-compensated.</p><a id="points">Download flight points CSV</a> · <a id="bounce">Download candidate CSV</a></section><div class="grid"><section class="panel"><h2>Flight path</h2><img id="path" alt="Observed flight path"></section><section class="panel"><h2>Selected delivery density</h2><img id="heat" alt="Counted flight observations"></section><section class="panel"><h2>All delivery flight observations</h2><img id="allflight" alt="All flight observation density"></section><section class="panel"><h2>Top bounce candidates</h2><img id="allbounce" alt="Top-ranked bounce location density"></section></div><section class="panel" id="spatialpanel" hidden><h2>Experimental pitch-relative estimates</h2><img id="spatial" alt="Provisional manually assisted pitch coordinates" style="max-width:440px;margin:auto"><p class="note">These are manual landmark-assisted estimates, not validated automatic pitch coordinates.</p></section><footer>Image-plane densities mix camera viewpoints; they are not physical dismissal zones or probabilities. Bounce candidates are not confirmed ground contact. This offline viewer displays exported results; run the analysis notebook to process new videos.</footer></main><script>
    const library=PAYLOAD;const $=id=>document.getElementById(id);function options(sel,items){sel.replaceChildren(...items.map(([v,t])=>{const o=document.createElement('option');o.value=v;o.textContent=t;return o}))}function chooseVideo(){let d=library[+$('dataset').value];options($('event'),d.events.map((e,i)=>[i,e.event]));$('mode').textContent=d.mode;for(let [i,f] of [['allflight','all_flight.png'],['allbounce','all_bounce.png']])$(i).src=d.id+'/'+f;$('spatialpanel').hidden=!d.spatial;if(d.spatial)$('spatial').src=d.id+'/spatial.png';chooseEvent()}function chooseEvent(){let d=library[+$('dataset').value],e=d.events[+$('event').value];if(!e)return;$('video').src=e.asset+'trajectory.mp4';$('path').src=e.asset+'path.png';$('heat').src=e.asset+'heatmap.png';$('points').href=e.asset+'points.csv';$('bounce').href=e.asset+'bounce_candidates.csv';$('stats').replaceChildren(...[['Source frames',e.frames],['Flight observations',e.flight_points],['Bounce candidates',e.bounce_candidates],['Top candidate frame',e.top_frame??'Unresolved']].map(([l,v])=>{const n=document.createElement('div');n.className='stat';n.textContent=l;const b=document.createElement('b');b.textContent=v;n.append(b);return n}))}options($('dataset'),library.map((d,i)=>[i,d.name]));$('dataset').onchange=chooseVideo;$('event').onchange=chooseEvent;if(library.length)chooseVideo();</script></html>'''
    (root/'index.html').write_text(page.replace('PAYLOAD',encoded),encoding='utf-8')
    return root/'index.html'

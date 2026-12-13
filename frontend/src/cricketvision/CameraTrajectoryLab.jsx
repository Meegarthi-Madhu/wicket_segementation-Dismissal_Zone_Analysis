import React, {useEffect, useState} from 'react';

class CameraBoundary extends React.Component {
  constructor(props) { super(props); this.state={error:null}; }
  static getDerivedStateFromError(error) {return {error};}
  render() {
    return this.state.error ? <section className="panel" role="alert">Camera viewer unavailable: {String(this.state.error.message||this.state.error)}</section> : this.props.children;
  }
}

async function checked(response) {
  if (!response.ok) {
    let detail;
    try { detail=(await response.json()).detail; } catch {}
    throw Error(typeof detail==='string'?detail:`Request failed (${response.status})`);
  }
  return response;
}

function CameraLab({datasetId,entry}) {
  const [data,setData]=useState(null),[busy,setBusy]=useState(false),[error,setError]=useState(''),[index,setIndex]=useState(0),[image,setImage]=useState(null),[frameError,setFrameError]=useState(''),[show,setShow]=useState(true),[attempt,setAttempt]=useState(0),[request,setRequest]=useState(0);
  const path=encodeURIComponent(datasetId)+'/'+encodeURIComponent(entry.event);
  useEffect(()=>{
    if (!request) return;
    const controller=new AbortController();
    setBusy(true);setData(null);setError('');setImage(null);
    fetch('/api/camera-trail/'+path,{signal:controller.signal}).then(checked).then(r=>r.json()).then(result=>{
      if(controller.signal.aborted)return;
      const at=result.points.findIndex(p=>p.frame===result.candidate_frame);
      setIndex(at>=0?at:0);setData(result);
    }).catch(e=>{if(!controller.signal.aborted)setError(e.message)}).finally(()=>{if(!controller.signal.aborted)setBusy(false)});
    return ()=>controller.abort();
  },[path,request]);
  const point=data?.points[index];
  const frame=point?.frame;
  useEffect(()=>{
    if(frame===undefined)return;
    const controller=new AbortController();let url;
    setImage(null);setFrameError('');
    fetch('/api/camera-frame/'+path+'?frame='+frame,{signal:controller.signal}).then(checked).then(r=>r.blob()).then(blob=>{
      if(controller.signal.aborted)return;
      url=URL.createObjectURL(blob);setImage({frame,url});
    }).catch(e=>{if(!controller.signal.aborted)setFrameError(e.message)});
    return ()=>{controller.abort();if(url)URL.revokeObjectURL(url);};
  },[path,frame,attempt]);
  const trail=frame===undefined?[]:(data.frames[String(frame)]||[]);
  const color=f=>data?.candidate_frame!=null&&f>data.candidate_frame?'#ffd166':'#72ffd1';
  return <section className="panel">
    <div className="eyebrow">CAMERA-AWARE VIDEO LAB</div>
    <h2>Camera-aligned ball markings</h2>
    <p className="muted">Inspect actual observed positions on an exact delivery frame. Previous points are transformed into the selected camera view only when adjacent-frame alignment passes validation.</p>
    <button className="primary" disabled={busy} onClick={()=>setRequest(n=>n+1)}>{busy?'Estimating camera alignment…':data?'Recalculate alignment':'Load camera-aware trajectory'}</button>
    {error&&<p role="alert" className="muted">{error}</p>}
    {data&&point&&<>
      <p className="muted">Accepted adjacent-frame transformations: {data.accepted_steps}/{data.total_steps}. {data.reason||'A rejected transformation breaks the history.'} Display-only, not a physical trajectory or tracking accuracy score.</p>
      <div className="selectrow"><label><input type="checkbox" checked={show} onChange={e=>setShow(e.target.checked)}/> Show aligned history</label><span>Source frame {frame} · {(frame/data.fps).toFixed(3)} s</span></div>
      <div style={{position:'relative',background:'#081611',aspectRatio:data.width+'/'+data.height,overflow:'hidden',borderRadius:10,margin:'12px 0'}}>
        {image?.frame===frame?<svg viewBox={`0 0 ${data.width} ${data.height}`} width="100%" height="100%" aria-label="Camera aligned observed ball positions">
          <image href={image.url} x="0" y="0" width={data.width} height={data.height}/>
          {show&&trail.map((p,i)=>i>0&&p.frame-trail[i-1].frame===1?<line key={'l'+p.frame} x1={trail[i-1].x} y1={trail[i-1].y} x2={p.x} y2={p.y} stroke={color(p.frame)} strokeWidth="3" strokeLinecap="round"/>:null)}
          {show&&trail.map(p=><circle key={p.frame} cx={p.x} cy={p.y} r="4" fill={color(p.frame)} stroke="#09291e" strokeWidth="1"/>)}
          {show&&trail.filter(p=>p.frame===data.candidate_frame).map(p=><circle key={'b'+p.frame} cx={p.x} cy={p.y} r="12" fill="none" stroke="#ff8a63" strokeWidth="3"/>)}
          <circle cx={point.x} cy={point.y} r="8" fill={color(point.frame)} stroke="white" strokeWidth="2"/>
          {point.frame===data.candidate_frame&&<circle cx={point.x} cy={point.y} r="13" fill="none" stroke="#ff8a63" strokeWidth="3"/>}
        </svg>:<p style={{padding:16,color:'white'}}>{frameError||'Loading exact source frame…'}</p>}
      </div>
      {frameError&&<button className="secondary" onClick={()=>setAttempt(n=>n+1)}>Retry frame</button>}
      <label>Inspect retained observation {index+1} of {data.points.length}</label>
      <input aria-label="Inspect observed ball frame" type="range" min="0" max={data.points.length-1} step="1" value={index} onChange={e=>setIndex(Number(e.target.value))} style={{width:'100%'}}/>
      <div className="buttons"><button className="secondary" disabled={index===0} onClick={()=>setIndex(i=>i-1)}>Previous observation</button><button className="secondary" disabled={index===data.points.length-1} onClick={()=>setIndex(i=>i+1)}>Next observation</button><button className="secondary" disabled={data.candidate_frame==null} onClick={()=>setIndex(data.points.findIndex(p=>p.frame===data.candidate_frame))}>Rank-one candidate</button></div>
      <p className="muted">X: {point.x.toFixed(2)} px · Y: {point.y.toFixed(2)} px · {trail.length} aligned/current observations{point.confidence!=null?' · confidence '+point.confidence.toFixed(3):''}</p>
      <div className="links"><span style={{color:'#72ffd1'}}>● {data.candidate_frame==null?'Observed positions':'Up to rank-one candidate'}</span>{data.candidate_frame!=null&&<><span style={{color:'#ffd166'}}>● After candidate</span><span style={{color:'#ff8a63'}}>○ Provisional candidate</span></>}</div>
      <p className="muted">Only consecutive observed frames are connected. No new detections, interpolation, bounce reranking or physical pitch calibration are performed.</p>
    </>}
  </section>;
}
export default function CameraTrajectoryLab(props) {return <CameraBoundary key={props.entry.asset}><CameraLab key={props.entry.asset} {...props}/></CameraBoundary>;}

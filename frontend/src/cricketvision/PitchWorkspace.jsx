import AutoPitchPanel from './AutoPitchPanel';
import React, {useEffect, useState} from 'react';
import AssistedPitchHeatmap from './AssistedPitchHeatmap';
import {selectedSamples} from './ImageBounceHeatmap';

class PitchErrorBoundary extends React.Component {
  constructor(props) { super(props); this.state = {error: null}; }
  static getDerivedStateFromError(error) { return {error}; }
  render() {
    if (this.state.error) return <div className="notice error" role="alert">Pitch rendering error: {String(this.state.error.message || this.state.error)}</div>;
    return this.props.children;
  }
}
function parsePoints(text) {
  const [header, ...lines] = text.replace(/^\uFEFF/, '').trim().split(/\r?\n/);
  const cols = header.split(',').map(s => s.trim().replace(/^"|"$/g,''));
  const ix = ['frame','x','y','confidence'].map(k => cols.indexOf(k));
  if (ix.slice(0,3).some(i=>i<0)) throw new Error('Missing frame, x or y CSV column');
  const n = v => v == null || !String(v).trim() ? NaN : Number(v);
  return lines.filter(l=>l.trim()).map(l=>{
    const c=l.split(',');
    return {frame:n(c[ix[0]]),x:n(c[ix[1]]),y:n(c[ix[2]]),confidence:n(c[ix[3]])};
  }).filter(p=>Number.isInteger(p.frame)&&Number.isFinite(p.x)&&Number.isFinite(p.y));
}
export default function PitchWorkspace({dataset}) {
  const [state,setState]=useState({loading:true,analysis:null,errors:[]});
  const [retry,setRetry]=useState(0);
  useEffect(()=>{
    const controller=new AbortController();
    let alive=true;
    setState({loading:true,analysis:null,errors:[]});
    async function load(){
      if(!dataset){if(alive)setState({loading:false,analysis:null,errors:[]});return;}
      const eligible=(dataset.events||[]).filter(e=>Array.isArray(e.bounce)&&e.bounce.length===1&&Number.isInteger(e.top_frame));
      const results=await Promise.allSettled(eligible.map(async entry=>{
        const url='/media/'+entry.asset.split('/').map(encodeURIComponent).join('/')+'points.csv';
        const response=await fetch(url,{signal:controller.signal,cache:'no-store'});
        if(!response.ok)throw new Error('Coordinate request HTTP '+response.status);
        const trajectory=parsePoints(await response.text());
        const event={event_id:entry.event,localization:{start_seconds:entry.start,end_seconds:entry.end},advanced:{trajectory,provisional_bounces:entry.bounce,top_provisional_bounce_frame:entry.top_frame,physical_contact_verified:false,coordinate_system:'source_image_pixels'}};
        const check={source:dataset.video,events:[event]};
        if(selectedSamples(check).length!==1)throw new Error('Candidate does not match a unique retained observation');
        return event;
      }));
      const events=results.filter(r=>r.status==='fulfilled').map(r=>r.value);
      const errors=results.flatMap((r,i)=>r.status==='rejected'?[eligible[i].event+': '+String(r.reason?.message||r.reason)]:[]);
      if(alive)setState({loading:false,errors,analysis:{source:{fps:dataset.video.fps,width:dataset.video.width,height:dataset.video.height},summary:{localized_deliveries:events.length},validation:{physical_bounce_accuracy_verified:false,independent_accuracy_verified:false},events}});
    }
    load().catch(err=>{if(alive)setState({loading:false,analysis:null,errors:[String(err.message||err)]});});
    return()=>{alive=false;controller.abort();};
  },[dataset,retry]);
  if(!dataset)return <section className="panel">Select a saved analysis dataset first.</section>;
  const possible=(dataset.events||[]).filter(e=>e.bounce?.length===1&&Number.isInteger(e.top_frame)).length;
  return <div className="integrated-analytics pitch-workspace">
    <AutoPitchPanel key={dataset.id} dataset={dataset}/>
    <details className="studio733-disclosure"><summary>Manual pitch correction <small>Optional six-landmark calibration; separate conditional evidence.</small></summary><div className="studio733-disclosure-body">

    <section className="panel"><div className="eyebrow">PITCH CALIBRATION WORKSPACE</div><h2>Map the delivery onto the pitch</h2><p className="muted">Select a candidate, mark six visible landmarks and calculate a conditional ground-plane projection. This is assisted mapping, not verified physical contact.</p><div className="panel-heading"><strong>{dataset.name}</strong><button className="secondary" disabled={state.loading} onClick={()=>setRetry(n=>n+1)}>Reload candidates</button></div><p>{possible} potential unique candidates · {state.loading?'checking observation files…':`${state.analysis?.events.length||0} observation-supported candidates`}</p>{state.errors.length>0&&<div className="notice error" role="alert">{state.errors.map((s,i)=><div key={i}>{s}</div>)}</div>}</section>
    {state.loading?<section className="panel" role="status">Loading pitch evidence…</section>:state.analysis?<PitchErrorBoundary key={dataset.id+':'+retry}><AssistedPitchHeatmap analysis={state.analysis} datasetId={dataset.id}/></PitchErrorBoundary>:<section className="panel">Unable to load pitch evidence. Review the error above and reload.</section>}
    </div></details>
  </div>;
}

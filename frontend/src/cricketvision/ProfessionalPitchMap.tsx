import React, { useId, useRef, useState } from 'react';
type Point = {event_id:string; frame:number; lateral_m:number; distance_m:number};
export default function ProfessionalPitchMap({points,title,note,evidence}:{points:Point[];title:string;note:string;evidence?:unknown}) {
  const [mode,setMode]=useState<'hotspots'|'counts'>('hotspots');
  const [selection,setSelection]=useState('');
  const [focused,setFocused]=useState('');
  const svg=useRef<SVGSVGElement>(null);
  const id=useId().replace(/[^a-zA-Z0-9_-]/g,'');
  const valid=points.filter(p=>Number.isFinite(p.lateral_m)&&Number.isFinite(p.distance_m)&&Math.abs(p.lateral_m)<=1.52&&p.distance_m>=0&&p.distance_m<=20.12);
  const shown=valid.filter(p=>!selection||p.event_id===selection);
  const active=shown.find(p=>p.event_id===focused)||(shown.length===1?shown[0]:undefined);
  const bins=new Map<number,number>();
  for(const p of shown){const c=Math.min(7,Math.max(0,Math.floor((p.lateral_m+1.52)/3.04*8)));const r=Math.min(19,Math.max(0,Math.floor(p.distance_m/20.12*20)));const k=r*8+c;bins.set(k,(bins.get(k)||0)+1);}
  const x=(m:number)=>184+(m+1.52)/3.04*112;
  const y=(m:number)=>48+m/20.12*388;
  const max=Math.max(1,...bins.values());
  function download(content:Blob,name:string){const url=URL.createObjectURL(content);const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  function exportSVG(){if(!svg.current)return;download(new Blob([new XMLSerializer().serializeToString(svg.current)],{type:'image/svg+xml;charset=utf-8'}),'CricketVision_conditional_pitch.svg');}
  return <section className="aa-card" style={{marginTop:16}}>
    <h3>{title}</h3>
    <p><strong>{valid.length} conditional projected candidate{valid.length===1?'':'s'}</strong> · {shown.length} displayed · {bins.size} occupied count bins</p>
    <p className="fine-print">{note}</p>
    <div className="button-row"><button aria-pressed={mode==='hotspots'} onClick={()=>setMode('hotspots')}>Hotspot markers</button><button aria-pressed={mode==='counts'} onClick={()=>setMode('counts')}>Raw count bins</button><label>Delivery <select value={selection} onChange={e=>setSelection(e.target.value)}><option value="">All deliveries</option>{valid.map(p=><option key={p.event_id} value={p.event_id}>{p.event_id}</option>)}</select></label></div>
    <svg ref={svg} xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 514" role="img" aria-label="Conditional cricket pitch candidate distribution; not measured bounce locations" style={{display:'block',width:'100%',maxWidth:540,margin:'12px auto',fontFamily:'system-ui,sans-serif'}}>
      <defs><radialGradient id={id+'heat'}><stop offset="0%" stopColor="#dc2626"/><stop offset="38%" stopColor="#f97316"/><stop offset="70%" stopColor="#fde047" stopOpacity=".78"/><stop offset="100%" stopColor="#fde047" stopOpacity="0"/></radialGradient><clipPath id={id+'clip'}><rect x="184" y="48" width="112" height="388"/></clipPath></defs>
      <rect width="480" height="514" rx="12" fill="#101d28"/>
      <rect x="76" y="24" width="328" height="440" rx="8" fill="#234a32"/>
      {Array.from({length:11},(_,i)=><rect key={i} x="76" y={24+i*40} width="328" height="20" fill="#315f3b"/>)}
      <rect x="184" y="48" width="112" height="388" fill="#bca786" stroke="#e5d4ad"/>
      {[0,5,10,15,20.12].map(m=><g key={m}><line x1="184" x2="296" y1={y(m)} y2={y(m)} stroke="#f3e6c5" strokeDasharray="4 4" opacity=".7"/><text x="173" y={y(m)+4} textAnchor="end" fontSize="11" fill="#f3f4f6">{m===20.12?'20.12':m} m</text></g>)}
      {mode==='counts'&&valid.length>=2&&[...bins].map(([k,n])=><g key={k}><rect x={184+k%8*14} y={48+Math.floor(k/8)*19.4} width="14" height="19.4" fill={n>1&&n===max?'#ef4444':'#fde047'}/><text x={191+k%8*14} y={61+Math.floor(k/8)*19.4} fontSize="10" fontWeight="700" textAnchor="middle" fill="#18212a">{n}</text></g>)}
      <g clipPath={`url(#${id}clip)`}>{mode==='hotspots'&&valid.length>=2&&shown.map(p=><ellipse key={p.event_id} cx={x(p.lateral_m)} cy={y(p.distance_m)} rx="28" ry="27" fill={`url(#${id}heat)`}/>)}</g>
      {[0,1.22,18.90,20.12].map(m=><line key={m} x1="175" x2="305" y1={y(m)} y2={y(m)} stroke="#fff5dc" strokeWidth="1.8"/>)}
      {[0,20.12].map(m=><g key={m}>{[-3,0,3].map(k=><circle key={k} cx={240+k} cy={y(m)} r="1.6" fill="#fffae8" stroke="#5d4d37" strokeWidth=".5"/>)}</g>)}
      {shown.map(p=><g className="studio733-marker" key={p.event_id} role="button" tabIndex={0} aria-label={`${p.event_id}: ${p.distance_m.toFixed(2)} metres from far stumps, lateral ${p.lateral_m.toFixed(2)} metres`} onClick={()=>setFocused(p.event_id)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();setFocused(p.event_id)}}}><circle cx={x(p.lateral_m)} cy={y(p.distance_m)} r={active?.event_id===p.event_id?6:4.5} fill="#fff4db" stroke={active?.event_id===p.event_id?'#132c2a':'#7f241c'} strokeWidth="1.7"><title>{p.event_id}: approx. {p.distance_m.toFixed(2)} m, lateral {p.lateral_m.toFixed(2)} m</title></circle>{shown.length===1&&<><line x1={x(p.lateral_m)+6} y1={y(p.distance_m)} x2="304" y2={y(p.distance_m)} stroke="#fff2c2" opacity=".65"/><text x="310" y={y(p.distance_m)-3} fontSize="11" fill="#fff">{p.event_id}</text><text x="310" y={y(p.distance_m)+11} fontSize="10" fill="#f6e7b6">~{p.distance_m.toFixed(1)} m</text></>}</g>)}
      <text x="240" y="19" fill="#e8f2e8" textAnchor="middle" fontSize="11" fontWeight="700">BATTING END · assumed</text>
      <text x="240" y="457" fill="#e8f2e8" textAnchor="middle" fontSize="11" fontWeight="700">BOWLING END</text>
      {!valid.length&&<text x="240" y="242" fill="#fff" textAnchor="middle" fontSize="13">No eligible positions</text>}
      <text x="240" y="482" textAnchor="middle" fontSize="11" fill="#e8eef4">{mode==='hotspots'?'Fixed-size halos · not statistical density':'8 × 20 raw count bins · counts, not accuracy'}</text>
      <text x="240" y="498" textAnchor="middle" fontSize="10" fill="#d2dce4">Conditional only · contact unverified · schematic width</text>
    </svg>
    {shown.length>0&&<><div className="studio733-marker-list" aria-label="Inspect individual candidate">{shown.map(p=><button type="button" key={p.event_id} aria-pressed={active?.event_id===p.event_id} onClick={()=>setFocused(p.event_id)}>{p.event_id}</button>)}</div>{active?<div className="studio733-marker-detail"><strong>{active.event_id}</strong> · source frame {active.frame}<small>{active.distance_m.toFixed(2)} m from far stumps · lateral {active.lateral_m.toFixed(2)} m · conditional only</small></div>:<p className="fine-print">Select a marker or candidate label to inspect its coordinates.</p>}</>}
    <p className="fine-print">Hotspot colors are fixed-size visual emphasis, not probability, uncertainty or measured density. Raw count mode displays actual projected candidate counts. At least two eligible positions are required for heat shading; markers are shown for individual candidates. The pitch width is enlarged schematically for readability. Distances depend on approximate landmarks and the ground-contact assumption.</p>
    <div className="button-row"><button disabled={!valid.length} onClick={exportSVG}>Download pitch SVG</button>{evidence!==undefined&&<button disabled={!valid.length} onClick={()=>download(new Blob([JSON.stringify(evidence,null,2)],{type:'application/json'}),'CricketVision_pitch_projection_evidence.json')}>Download projection evidence JSON</button>}</div>
  </section>;
}

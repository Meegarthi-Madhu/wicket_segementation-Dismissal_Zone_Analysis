import React, {useState} from 'react';
import ProfessionalPitchMap from './ProfessionalPitchMap';
import type {Analysis} from './types';
import {selectedSamples} from './ImageBounceHeatmap';
import {mapCandidate,type XY,type Mapping} from './assistedPitch';

const labels=['Far left: popping crease × return crease','Far right: popping crease × return crease','Near right: popping crease × return crease','Near left: popping crease × return crease','Far middle stump base (ground level)','Near middle stump base (ground level)'];
type Record = Mapping & {event_id:string;frame:number;landmarks:XY[];candidate:XY};
export default function AssistedPitchHeatmap({analysis,datasetId}:{analysis:Analysis;datasetId:string}) {
  const samples=selectedSamples(analysis).filter(s=>analysis.events.find(e=>e.event_id===s.event_id)?.advanced?.provisional_bounces?.length===1);
  const [index,setIndex]=useState(0),[clicks,setClicks]=useState<XY[]>([]),[confirmed,setConfirmed]=useState(false),[loaded,setLoaded]=useState(false),[error,setError]=useState(''),[records,setRecords]=useState<Record[]>([]),[retry,setRetry]=useState(0);
  const sample=samples[index]; const {width,height}=analysis.source;
  const url=`/api/pitch-frame/${encodeURIComponent(datasetId)}/${encodeURIComponent(sample?.event_id??'')}?frame=${sample?.frame??-1}`;
  function reset(i:number){setIndex(i);setClicks([]);setConfirmed(false);setLoaded(false);setError('');setRetry(n=>n+1);}
  function save(){if(!sample||!confirmed||!loaded)return;try{const candidate:XY=[sample.x,sample.y];const mapped=mapCandidate(clicks,candidate,width,height);setRecords(old=>[...old.filter(p=>p.event_id!==sample.event_id),{...mapped,event_id:sample.event_id,frame:sample.frame,landmarks:clicks,candidate}]);setError('Conditional projection saved. Review the map; this is not physical verification.');}catch(e){setError(e instanceof Error?e.message:String(e));}}
  function download(){const data={dataset_id:datasetId,source_sha256:analysis.source.sha256??null,coordinate_system:'assisted_conditional_ground_plane_metres',physical_calibration_verified:false,ground_contact_verified:false,orientation_assumption:'far end batting end',records};const u=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='CricketVision_assisted_pitch.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);}
  return <section className="aa-card" style={{marginTop:16}}>
    <h3>Assisted on-pitch heatmap</h3><p>Optional manual calibration when automatic landmarks are unavailable. Use only a behind-bowler view with both ends visible. The orange ring is the selected detected candidate, not verified contact.</p>
    <p className="fine-print">Four fit landmarks and two held-out stump checks are required. Skip obscured or ambiguous frames. Do not guess missing landmarks. These manual checks are not independent physical validation. This view and its JSON export are separate from automatic PDF/XLSX/ZIP reports.</p>
    {sample ? <><label>Delivery <select value={index} onChange={e=>reset(Number(e.target.value))}>{samples.map((s,i)=><option key={s.event_id} value={i}>{s.event_id} · frame {s.frame}{records.some(p=>p.event_id===s.event_id)?' · mapped':''}</option>)}</select></label>
    <p><strong>{clicks.length<6?`Click ${clicks.length+1}/6: ${labels[clicks.length]}`:'Six landmarks selected'}</strong></p>
    <div style={{position:'relative',width:'100%',maxWidth:1000,aspectRatio:`${width}/${height}`,background:'#101e26'}}>
      <img key={retry} src={url} alt="Selected candidate frame from the saved original delivery clip" onLoad={e=>{setLoaded(e.currentTarget.naturalWidth===width&&e.currentTarget.naturalHeight===height);}} onError={()=>{setLoaded(false);setError('Candidate frame unavailable or failed validation; retry or select another delivery.');}} style={{width:'100%',height:'100%',objectFit:'contain'}}/>
      {loaded&&<svg viewBox={`0 0 ${width} ${height}`} style={{position:'absolute',inset:0,width:'100%',height:'100%',cursor:'crosshair'}} onClick={e=>{if(clicks.length>=6)return;const matrix=e.currentTarget.getScreenCTM();if(!matrix)return;const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(matrix.inverse());if(p.x>=0&&p.y>=0&&p.x<width&&p.y<height){setClicks(old=>[...old,[p.x,p.y]]);setError('');}}}>
        <circle cx={sample.x} cy={sample.y} r={width/100} fill="none" stroke="#ff9a35" strokeWidth={width/320}/>
        {clicks.length>=2&&<polyline points={clicks.slice(0,4).map(p=>p.join(',')).join(' ')+(clicks.length>=4?' '+clicks[0].join(','):'')} fill="none" stroke="#65dfff" strokeWidth={width/640}/>}
        {clicks.map(([x,y],i)=><g key={i}><circle cx={x} cy={y} r={width/150} fill="none" stroke={i<4?'#65dfff':'#f9e676'} strokeWidth={width/400}/><text x={x+width/100} y={y-width/100} fontSize={width/50} fill="white" stroke="#15202b" strokeWidth=".7">{i+1}</text></g>)}
      </svg>}
    </div>
    <div className="button-row"><button disabled={!clicks.length} onClick={()=>{setClicks(old=>old.slice(0,-1));setConfirmed(false);setError('');}}>Undo landmark</button><button onClick={()=>reset(index)}>Reset / reload</button><button disabled={!records.some(p=>p.event_id===sample.event_id)} onClick={()=>setRecords(old=>old.filter(p=>p.event_id!==sample.event_id))}>Remove mapping</button><button disabled={samples.length<2} onClick={()=>reset((index+1)%samples.length)}>Next delivery</button></div>
    <label><input type="checkbox" checked={confirmed} onChange={e=>setConfirmed(e.target.checked)}/> I can see all six landmarks, the camera faces the batting end, and the candidate is plausibly at ground contact (not verified).</label><div className="button-row"><button disabled={!loaded||clicks.length!==6||!confirmed} onClick={save}>Calculate conditional position</button></div>{error&&<p role="status">{error}</p>}
    </>:<p>No unique selected bounce candidates eligible for assisted calibration.</p>}
    <ProfessionalPitchMap points={records} title="Assisted conditional pitch visualization" note="Browser-local manual mappings. No independent ground-contact verification."/>
    {records.map(p=><p key={p.event_id} className="fine-print">{p.event_id} · {p.lateral_m.toFixed(2)} m lateral · {p.distance_m.toFixed(2)} m from far stumps · held-out pixel residuals {p.check_errors_px.map(n=>n.toFixed(1)).join(', ')}</p>)}
    <button disabled={!records.length} onClick={download}>Download assisted calibration JSON</button><p className="fine-print">*Assumed far batting end. Results are browser-local, conditional and not independently verified; export before changing analysis. Automatic mapping and image-space heatmaps remain separate.</p>
  </section>;
}

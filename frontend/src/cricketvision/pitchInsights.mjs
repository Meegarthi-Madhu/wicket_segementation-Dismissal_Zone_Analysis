// Presentation-only aggregation. No calibration, ranking or ground-contact selection.
export const LENGTHS=[{name:'Yorker area',lo:0,hi:2},{name:'Full length',lo:2,hi:4},{name:'Good length',lo:4,hi:6},{name:'Back of a length',lo:6,hi:8},{name:'Short length',lo:8,hi:20.12}];
export const lane=x=>x<-.5?'Left':x>.5?'Right':'Centre';
export function lengthOf(d){return LENGTHS.find((z,i)=>d>=z.lo&&(d<z.hi||(i===LENGTHS.length-1&&d<=z.hi)))?.name||'Unavailable';}
export function validPosition(r){return r?.projection_accepted===true&&Number.isFinite(r.conditional_lateral_m)&&Math.abs(r.conditional_lateral_m)<=1.52&&Number.isFinite(r.conditional_distance_from_far_stumps_m)&&r.conditional_distance_from_far_stumps_m>=0&&r.conditional_distance_from_far_stumps_m<=20.12;}
export function deliveryLocations(dataset,report){
 const by=new Map();
 for(const r of report?.reports||[]){if(!validPosition(r))continue; const a=by.get(r.event_id)||[];if(!a.some(p=>p.original_rank===r.original_rank&&p.original_candidate_frame===r.original_candidate_frame))a.push(r);by.set(r.event_id,a);}
 return (dataset?.events||[]).map((e,i)=>({event:e.event,entry:e,innings:Number(e.innings)>0?String(e.innings):e.event?.match(/^I(\d+)_/)?.[1]||'',label:e.event?.match(/^I\d+_W(\d+)$/)?`Wicket ${Number(e.event.match(/_W(\d+)$/)[1])}`:`Delivery ${i+1}`,positions:by.get(e.event)||[]}));
}
export function summarize(rows){
 const single=rows.filter(r=>r.positions.length===1),multiple=rows.filter(r=>r.positions.length>1),missing=rows.filter(r=>!r.positions.length);
 const bands=LENGTHS.map(z=>({...z,count:single.filter(r=>lengthOf(r.positions[0].conditional_distance_from_far_stumps_m)===z.name).length}));
 const zones=bands.flatMap(z=>['Left','Centre','Right'].map((side,i)=>({...z,side,col:i,count:single.filter(r=>lengthOf(r.positions[0].conditional_distance_from_far_stumps_m)===z.name&&lane(r.positions[0].conditional_lateral_m)===side).length})));
 return {single,multiple,missing,bands,zones};
}
export function possibleRange(row){const d=row.positions.map(p=>p.conditional_distance_from_far_stumps_m);return d.length?{min:Math.min(...d),max:Math.max(...d),lengths:[...new Set(d.map(lengthOf))]}:null;}

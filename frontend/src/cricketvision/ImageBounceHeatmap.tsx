import React from "react";
import type { Analysis } from './types';

export const COLS = 16, ROWS = 9;
export type Sample = { event_id: string; frame: number; x: number; y: number; col: number; row: number };
export type Bin = { col: number; row: number; count: number };
export function selectedSamples(analysis: Analysis): Sample[] {
  const {width, height} = analysis.source;
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return [];
  const output: Sample[] = [];
  const counts = new Map<string,number>();
  for (const e of analysis.events) counts.set(e.event_id,(counts.get(e.event_id) ?? 0)+1);
  for (const e of analysis.events) {
    const a = e.advanced;
    const frame = a?.top_provisional_bounce_frame;
    if (counts.get(e.event_id)!==1 || typeof frame !== 'number' || !Number.isInteger(frame) || frame<0) continue;
    const candidates = (a?.provisional_bounces ?? []).filter(p=>p.candidate_frame===frame);
    const observations = (a?.trajectory ?? []).filter(p=>p.frame===frame);
    if (candidates.length!==1 || observations.length!==1) continue;
    const {x,y} = candidates[0]; const p=observations[0];
    if (![x,y,p.x,p.y].every(Number.isFinite) || x<0 || y<0 || x>=width || y>=height || Math.hypot(x-p.x,y-p.y)>2) continue;
    output.push({event_id:e.event_id,frame,x,y,col:Math.floor(x/width*COLS),row:Math.floor(y/height*ROWS)});
  }
  return output;
}
export function countBins(samples: Sample[]): Bin[] {
  const bins = new Map<number,Bin>();
  for (const p of samples) {
    const index=p.row*COLS+p.col;
    const bin=bins.get(index) ?? {col:p.col,row:p.row,count:0};
    bin.count++; bins.set(index,bin);
  }
  return [...bins.values()].sort((a,b)=>a.row*COLS+a.col-b.row*COLS-b.col);
}
export function BounceHeatmap({bins, count, benchmark=false}: {bins:Bin[];count:number;benchmark?:boolean}) {
  const max=Math.max(1,...bins.map(b=>b.count));
  return <div className="aa-card" style={{marginTop:16}}>
    <h3>{benchmark?'Benchmark image-space bounce heatmap':'Image-space bounce candidate heatmap'}</h3>
    <p><strong>{count} selected candidate observation{count===1?'':'s'}</strong> · One per eligible delivery · 16 × 9 count bins</p>
    <svg viewBox="0 0 640 400" role="img" aria-label="Normalized video frame bounce candidate count heatmap, not physical pitch coordinates" style={{width:'100%',maxWidth:720,display:'block',margin:'12px auto'}}>
      <rect x="48" y="20" width="576" height="324" fill="#101e26" stroke="#64748b"/>
      {Array.from({length:COLS+1},(_,i)=><line key={'x'+i} x1={48+i*36} x2={48+i*36} y1={20} y2={344} stroke="#314252" strokeWidth="0.7"/>)}
      {Array.from({length:ROWS+1},(_,i)=><line key={'y'+i} x1={48} x2={624} y1={20+i*36} y2={20+i*36} stroke="#314252" strokeWidth="0.7"/>)}
      {bins.map(b=><g key={`${b.col}-${b.row}`}><rect x={48+b.col*36} y={20+b.row*36} width="36" height="36" fill={b.count/max>=.75?'#ef4444':b.count/max>=.4?'#f59e0b':'#fde68a'}><title>{b.count} selected candidate(s); column {b.col+1}, row {b.row+1}</title></rect><text x={66+b.col*36} y={42+b.row*36} fill="#101820" textAnchor="middle" fontWeight="bold" fontSize="15">{b.count}</text></g>)}
      {[0,25,50,75,100].map(v=><text key={'xt'+v} x={48+v*5.76} y="362" textAnchor="middle" fontSize="10" fill="#a8b8c7">{v}%</text>)}
      {[0,25,50,75,100].map(v=><text key={'yt'+v} x="42" y={24+v*3.24} textAnchor="end" fontSize="10" fill="#a8b8c7">{v}%</text>)}
      <text x="336" y="386" textAnchor="middle" fontSize="12" fill="#cbd5e1">Horizontal frame coordinate (%)</text>
      {!count && <text x="336" y="182" textAnchor="middle" fontSize="15" fill="#cbd5e1">No eligible selected observations</text>}
    </svg>
    <p className="fine-print">Vertical frame coordinate increases downward. Colors and numbers represent raw candidate counts; no smoothing or synthetic positions. Different camera views are not aligned. This is an image-space distribution, not a bowling-length map or a physical pitch heatmap. Ball identity and ground contact are unverified; small samples are not representative.</p>
  </div>;
}
export default function ImageBounceHeatmap({analysis}: {analysis: Analysis}) {
  const samples=selectedSamples(analysis);
  const bins=countBins(samples);
  function download() {
    const rows=['column_1_based,row_1_based,candidate_count,coordinate_system',...bins.map(b=>`${b.col+1},${b.row+1},${b.count},normalized_source_image`)];
    const url=URL.createObjectURL(new Blob([rows.join('\n')],{type:'text/csv;charset=utf-8'}));
    const link=document.createElement('a'); link.href=url; link.download='CricketVision_image_space_bounce_counts.csv'; link.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  return <><BounceHeatmap bins={bins} count={samples.length}/><button disabled={!samples.length} onClick={download}>Download image-space heatmap counts CSV</button></>;
}

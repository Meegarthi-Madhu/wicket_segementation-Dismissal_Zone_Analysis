export type XY = [number, number];
// Four visible popping/return-crease intersections, then two middle-stump bases.
export const WORLD: XY[] = [[-1.32,1.22],[1.32,1.22],[1.32,18.90],[-1.32,18.90],[0,0],[0,20.12]];
export type Mapping = { lateral_m:number; distance_m:number; check_errors_px:number[]; check_errors_m:number[] };
export function fit(src:XY[],dst:XY[]):number[] {
  if(src.length!==4 || dst.length!==4) throw Error('Four fit landmarks required.');
  const a:number[][]=[];
  for(let i=0;i<4;i++) {const [x,y]=src[i], [u,v]=dst[i]; a.push([x,y,1,0,0,0,-u*x,-u*y,u],[0,0,0,x,y,1,-v*x,-v*y,v]);}
  for(let j=0;j<8;j++) {let k=j; for(let i=j+1;i<8;i++) if(Math.abs(a[i][j])>Math.abs(a[k][j])) k=i;
    if(Math.abs(a[k][j])<1e-9) throw Error('Degenerate landmarks.');
    [a[k],a[j]]=[a[j],a[k]]; const d=a[j][j]; a[j]=a[j].map(n=>n/d);
    for(let i=0;i<8;i++) if(i!==j){const f=a[i][j];a[i]=a[i].map((n,l)=>n-f*a[j][l]);}
  }
  return [...a.map(row=>row[8]),1];
}
export function project(h:number[],[x,y]:XY):XY {
  const z=h[6]*x+h[7]*y+h[8]; if(!Number.isFinite(z)||Math.abs(z)<1e-8) throw Error('Unstable projection.');
  const p:XY=[(h[0]*x+h[1]*y+h[2])/z,(h[3]*x+h[4]*y+h[5])/z];
  if(!p.every(Number.isFinite)) throw Error('Invalid projection.'); return p;
}
export function mapCandidate(landmarks:XY[],candidate:XY,width:number,height:number):Mapping {
  if(!Number.isFinite(width)||!Number.isFinite(height)||width<=0||height<=0||landmarks.length!==6) throw Error('Six visible landmarks required.');
  if(![...landmarks,candidate].every(([x,y])=>Number.isFinite(x)&&Number.isFinite(y)&&x>=0&&x<width&&y>=0&&y<height)) throw Error('Invalid pixel position.');
  const norm=([x,y]:XY):XY=>[x/width,y/height]; const pts=landmarks.map(norm); const q=pts.slice(0,4);
  const cross=(a:XY,b:XY,c:XY)=>(b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]);
  if(q.some((p,i)=>cross(p,q[(i+1)%4],q[(i+2)%4])<=0.00005) || q[0][0]>=q[1][0] || q[3][0]>=q[2][0] || Math.min(q[2][1],q[3][1])-Math.max(q[0][1],q[1][1])<.08) throw Error('Crease intersections must form a convex far-to-near quadrilateral in a behind-bowler view.');
  const h=fit(q,WORLD.slice(0,4)); const inverse=fit(WORLD.slice(0,4),q);
  const check_errors_px:number[]=[]; const check_errors_m:number[]=[];
  for(let i=4;i<6;i++){const expected=project(inverse,WORLD[i]);const actual=project(h,pts[i]);
    const errPx=Math.hypot((expected[0]-pts[i][0])*width,(expected[1]-pts[i][1])*height); const errM=Math.hypot(actual[0]-WORLD[i][0],actual[1]-WORLD[i][1]);
    check_errors_px.push(errPx);check_errors_m.push(errM);
    if(errPx>Math.max(4,width*.00625) || Math.abs(actual[0]-WORLD[i][0])>.35 || Math.abs(actual[1]-WORLD[i][1])>.8) throw Error('Held-out stump-base check failed; review landmarks or skip.');
  }
  const [lateral_m,distance_m]=project(h,norm(candidate));
  if(lateral_m< -1.32||lateral_m>1.32||distance_m<1.22||distance_m>18.90) throw Error('Candidate outside the annotated crease rectangle; no extrapolation.');
  return {lateral_m,distance_m,check_errors_px,check_errors_m};
}

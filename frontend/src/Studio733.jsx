import React, {useState, useLayoutEffect} from 'react';

export function StudioIcon({name, size=20}) {
  const paths = {
    Dashboard: <><rect x="3" y="3" width="7" height="7" rx="1.2"/><rect x="14" y="3" width="7" height="7" rx="1.2"/><rect x="3" y="14" width="7" height="7" rx="1.2"/><rect x="14" y="14" width="7" height="7" rx="1.2"/></>,
    Deliveries: <><rect x="3" y="5" width="18" height="14" rx="2"/><path d="m10 9 5 3-5 3Z"/></>,
    Heatmaps: <><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M9 3v18M15 3v18M3 9h18M3 15h18"/><path d="M10 10h4v4h-4Z" fill="currentColor" stroke="none"/></>,
    sun: <><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M19.07 4.93l-1.42 1.42m-11.3 11.3-1.42 1.42"/></>,
    moon: <path d="M20.8 14.1A8.8 8.8 0 0 1 9.9 3.2 9 9 0 1 0 20.8 14.1Z"/>,
    refresh: <><path d="M20 7v5h-5M4 17v-5h5"/><path d="M5.5 8a7 7 0 0 1 12-2l2.5 6M4 12l2.5 6a7 7 0 0 0 12-2"/></>,
    ball: <><circle cx="12" cy="12" r="9"/><path d="M6 5.3c.2 5.7 7 12.5 12.7 12.7M8.8 4.1c.1 4.6 6.3 10.8 11 11"/></>,
    upload: <><path d="M12 16V4m-5 5 5-5 5 5M4 16v4h16v-4"/></>,
    arrow: <path d="M5 12h14m-6-6 6 6-6 6"/>
  };
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">{paths[name]||paths.Dashboard}</svg>;
}
function initialTheme() {
  try {
    const stored=localStorage.getItem('cricket-studio-theme');
    if(stored==='light'||stored==='dark')return stored;
  } catch {}
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches?'dark':'light';
}
export function ThemeToggle() {
  const [theme,setTheme]=useState(initialTheme);
  useLayoutEffect(()=>{
    document.documentElement.dataset.theme=theme;
    try {localStorage.setItem('cricket-studio-theme',theme);} catch {}
  },[theme]);
  const dark=theme==='dark';
  return <button type="button" className="theme-toggle" role="switch" aria-checked={dark} aria-label="Dark theme" title={dark?'Switch to light theme':'Switch to dark theme'} onClick={()=>setTheme(t=>t==='dark'?'light':'dark')}>
    <span className="theme-toggle-label">{dark?'Dark':'Light'}</span>
    <span className="theme-track"><span className="theme-thumb"><StudioIcon name={dark?'moon':'sun'} size={14}/></span></span>
  </button>;
}
export function WorkspaceIntro({dataset,onExplore,onHeatmaps}) {
  const ready=!!dataset?.events?.length;
  return <section className="workspace-intro" aria-label="Analysis workspace">
    <div className="workspace-copy"><span className="workspace-kicker"><span className="kicker-line"/> MATCH CENTRE</span>
      <h2>{dataset?.name||'Start your next analysis'}</h2>
      <p>{dataset?'Review observed trajectories, inspect deliveries and explore candidate distributions.':'Choose a cricket recording to begin, or select a previously saved analysis.'}</p>
      <div className="workspace-actions"><a className="primary" href="#new-analysis"><StudioIcon name="upload" size={16}/> New analysis</a><button className="secondary" disabled={!ready} onClick={onExplore}>Review deliveries <StudioIcon name="arrow" size={16}/></button><button className="text-action" disabled={!ready} onClick={onHeatmaps}>Explore heatmaps <StudioIcon name="arrow" size={15}/></button></div>
    </div>
    <div className="workspace-facts"><span className="workspace-facts-label">SOURCE VIDEO</span>{dataset?.video?<><strong>{dataset.video.width} × {dataset.video.height}</strong><span>{Number(dataset.video.fps).toFixed(2).replace(/\.00$/,'')} FPS <span aria-hidden="true">·</span> {Math.round(dataset.video.duration)} sec</span></>:<><strong>No dataset selected</strong><span>Upload a clip to get started.</span></>}</div>
  </section>;
}

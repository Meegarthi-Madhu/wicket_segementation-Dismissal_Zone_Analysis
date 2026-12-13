"""Read-only camera-aligned display service for published local results."""
import csv
import json
import math
import re
import threading
from pathlib import Path

import cv2
from fastapi import HTTPException
from fastapi.responses import Response
from cricketvision_camera_trajectory import make_trail

_lock = threading.Lock()
MAX_CLIP_FRAMES = 480


def load_delivery(root, dataset_id, event_id):
    if not all(re.fullmatch(r'[A-Za-z0-9_-]{1,128}', s) for s in (dataset_id, event_id)):
        raise HTTPException(400, 'Invalid dataset or delivery identifier')
    root = Path(root).resolve()
    base = root / dataset_id
    folder = base / event_id
    paths = [base/'summary.json', folder/'points.csv', folder/'original.mp4']
    if not all(p.resolve().is_relative_to(root) for p in paths):
        raise HTTPException(400, 'Invalid result path')
    if not all(p.is_file() for p in paths):
        raise HTTPException(404, 'Published delivery assets unavailable')
    try:
        data = json.loads(paths[0].read_text(encoding='utf-8-sig'))
        if data['id'] != dataset_id:
            raise ValueError('Dataset identity mismatch')
        matches = [e for e in data['events'] if e.get('event') == event_id]
        if len(matches) != 1:
            raise HTTPException(404, 'Delivery unavailable')
        event = matches[0]
        if event['asset'] != f'{dataset_id}/{event_id}/':
            raise ValueError('Asset identity mismatch')
        width, height, fps = (float(data['video'][k]) for k in ('width', 'height', 'fps'))
        if not all(math.isfinite(v) and v > 0 for v in (width, height, fps)) or (width, height) != (1280, 720):
            raise ValueError('Unsupported video geometry')
        first = float(event['start']) * fps
        if not math.isfinite(first) or abs(first-round(first)) > .01 or first < 0:
            raise ValueError('Invalid source interval')
        start, count = round(first), int(event['frames'])
        if count < 1 or count > MAX_CLIP_FRAMES:
            raise ValueError(f'Camera viewer supports clips of up to {MAX_CLIP_FRAMES} frames')
        points = {}
        with paths[1].open(encoding='utf-8-sig', newline='') as file:
            for row in csv.DictReader(file):
                f, x, y = (float(row[k]) for k in ('frame','x','y'))
                if not all(math.isfinite(v) for v in (f,x,y)) or not f.is_integer() or not (start <= f < start+count and 0 <= x < width and 0 <= y < height):
                    raise ValueError('Invalid retained observation')
                frame = int(f)
                if frame in points:
                    raise ValueError('Duplicate retained frame')
                p = {'frame':frame, 'x':x, 'y':y}
                try:
                    conf = float(row.get('confidence',''))
                    if math.isfinite(conf) and 0 <= conf <= 1:
                        p['confidence'] = conf
                except (TypeError, ValueError):
                    pass
                points[frame] = p
        if not points:
            raise ValueError('No retained flight observations')
        points = sorted(points.values(), key=lambda p:p['frame'])
        # Only show a rank-one marker if it matches a retained observation.
        top = event.get('top_frame')
        candidate = None
        for p in points:
            if p['frame'] != top:
                continue
            matches = [c for c in event.get('bounce',[]) if c.get('candidate_frame') == top and c.get('rank') == 1]
            if len(matches) == 1:
                c = matches[0]
                if math.hypot(float(c['x'])-p['x'],float(c['y'])-p['y']) <= 2:
                    candidate = p['frame']
        return paths[2], start, count, int(width), int(height), fps, points, candidate
    except HTTPException:
        raise
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        raise HTTPException(409, f'Camera display evidence unavailable: {exc}') from exc


def open_checked(clip, count, fps):
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != count or abs(cap.get(cv2.CAP_PROP_FPS)-fps) > .05:
        cap.release()
        raise HTTPException(409, 'Original clip metadata does not match result')
    return cap


def install_camera_routes(app, root):
    @app.get('/api/camera-trail/{dataset_id}/{event_id}')
    def camera_trail(dataset_id: str, event_id: str):
        clip, start, count, width, height, fps, points, candidate = load_delivery(root,dataset_id,event_id)
        if not _lock.acquire(blocking=False):
            raise HTTPException(429, 'Camera viewer busy; retry')
        try:
            cap = open_checked(clip,count,fps)
            cap.release()
            # The original teammate function reads indices relative to its video.
            local_points = [{**p,'frame':p['frame']-start} for p in points]
            result = make_trail(clip, {'advanced':{'trajectory':local_points}}, width,height)
            frames = {}
            for k, trail in result['frames'].items():
                frames[str(int(k)+start)] = [{**p,'frame':p['frame']+start} for p in trail]
            # Failed/unsupported alignment is never replaced with an unaligned trail.
            # Current observed centers remain available as a safe fallback.
            for p in points:
                if not frames.get(str(p['frame'])):
                    frames[str(p['frame'])] = [p]
            return dict(width=width,height=height,fps=fps,start=start,points=points,
                        candidate_frame=candidate,frames=frames,
                        accepted_steps=result['accepted_steps'],total_steps=result['total_steps'],
                        method=result['method'],reason=result.get('reason'))
        except cv2.error as exc:
            raise HTTPException(409, 'Camera alignment failed; original delivery remains available') from exc
        finally:
            _lock.release()

    @app.get('/api/camera-frame/{dataset_id}/{event_id}')
    def camera_frame(dataset_id: str, event_id: str, frame: int):
        clip,start,count,width,height,fps,points,_ = load_delivery(root,dataset_id,event_id)
        if frame not in {p['frame'] for p in points}:
            raise HTTPException(409, 'Frame is not a retained observation')
        if not _lock.acquire(blocking=False):
            raise HTTPException(429, 'Camera viewer busy; retry')
        cap = None
        try:
            cap = open_checked(clip,count,fps)
            local = frame-start
            # Sequential decode rather than a browser's approximate time seek.
            for _ in range(local+1):
                ok,image = cap.read()
                if not ok:
                    raise HTTPException(409, 'Frame decode failed')
            if image.shape[:2] != (height,width) or abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-(local+1)) > .5:
                raise HTTPException(409, 'Decoded frame mismatch')
            ok,encoded = cv2.imencode('.png',image)
            if not ok:
                raise HTTPException(500, 'Frame encoding failed')
            return Response(encoded.tobytes(),media_type='image/png',headers={'Cache-Control':'private, no-store'})
        finally:
            if cap is not None:
                cap.release()
            _lock.release()

"""Normalize newly uploaded video only. Saved analyses and replay bypass this module."""
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from fractions import Fraction
from pathlib import Path

PROFILE = 'norm1'
EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v', '.mpg', '.mpeg', '.ts')

def upload_limit_bytes():
    try:
        n = int(os.environ.get('CRICKET_MAX_UPLOAD_GB', '5'))
        if n <= 0: raise ValueError
    except ValueError:
        raise ValueError('CRICKET_MAX_UPLOAD_GB must be a positive integer')
    return n * 1024**3

def _rate(value):
    try:
        r = Fraction(str(value))
        if r <= 0 or not math.isfinite(float(r)): return None
        return r.limit_denominator(1001)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None

def probe(source, ffmpeg):
    # ffprobe is optional: the existing imageio-ffmpeg dependency provides only ffmpeg.
    exe = shutil.which('ffprobe')
    if exe:
        r = subprocess.run([exe, '-v', 'error', '-protocol_whitelist', 'file,pipe', '-select_streams', 'V:0', '-show_entries', 'stream=avg_frame_rate,r_frame_rate,duration:format=duration', '-of', 'json', str(source)], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60)
        if r.returncode == 0:
            try:
                info = json.loads(r.stdout); s = info['streams'][0]
                rate = _rate(s.get('avg_frame_rate')) or _rate(s.get('r_frame_rate'))
                duration = None
                for value in (s.get('duration'), info.get('format', {}).get('duration')):
                    try:
                        d = float(value)
                        if math.isfinite(d) and d > 0: duration = d; break
                    except (ValueError, TypeError): pass
                if rate: return rate, duration
            except (ValueError, KeyError, IndexError, TypeError): pass
    r = subprocess.run([str(ffmpeg), '-nostdin', '-hide_banner', '-protocol_whitelist', 'file,pipe', '-i', str(source)], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60)
    for line in r.stderr.splitlines():
        if 'Video:' not in line or 'attached pic' in line.lower(): continue
        m = re.search(r'([\d.]+)\s+fps\b', line)
        if not m: continue
        rate = _rate(m.group(1))
        if rate is None: continue
        for standard in (Fraction(24000,1001), Fraction(30000,1001), Fraction(60000,1001)):
            if abs(float(rate-standard)) < .015: rate = standard; break
        duration = None
        d = re.search(r'Duration:\s*(\d+):(\d+):([\d.]+)', r.stderr)
        if d: duration = 3600*int(d[1])+60*int(d[2])+float(d[3])
        return rate, duration
    raise ValueError('Unable to read a valid video stream and frame rate. Check that the upload is a playable video.')

def prepare_video(source, mode, key, uploads, ffmpeg, validate, progress):
    source = Path(source); folder = Path(uploads)/'normalized'; folder.mkdir(parents=True, exist_ok=True)
    dest = folder/(key+'.mp4')
    progress('Preparing video — checking format and frame rate')
    if dest.is_file():
        try:
            validate(dest)
            progress('Using saved normalized video')
            return dest
        except Exception:
            dest.unlink()
    rate, duration = probe(source, ffmpeg)
    # Do not invent extra observations by upsampling very low frame rates.
    if rate < 15:
        raise ValueError('Video frame rate below 15 FPS; reliable ball tracking is not supported. Use a higher-frame-rate recording.')
    rate = min(rate, Fraction(60,1))
    if mode == 'quick' and duration is not None and duration > 8.05:
        raise ValueError('Quick mode is for one delivery (up to 8 seconds). Choose Full Match for longer recordings; no video was trimmed.')
    if shutil.disk_usage(folder).free < 256 * 1024**2:
        raise ValueError('Insufficient free disk space for video preprocessing.')
    fps = f'{rate.numerator}/{rate.denominator}'
    # DAR includes non-square source pixels. No cropping or stretching; black padding if needed.
    vf = ("setpts=PTS-STARTPTS,fps="+fps+":round=near,"
          "scale=w='max(2,trunc(min(1280,720*dar)/2)*2)':h='max(2,trunc(min(720,1280/dar)/2)*2)',"
          "setsar=1,pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=black")
    temp = folder/(key+'.'+uuid.uuid4().hex+'.tmp.mp4')
    cmd = [str(ffmpeg), '-nostdin', '-hide_banner', '-loglevel', 'error', '-xerror', '-y', '-threads', '2', '-protocol_whitelist', 'file,pipe', '-i', str(source), '-map', '0:V:0', '-vf', vf, '-an', '-sn', '-dn', '-map_metadata', '-1', '-map_chapters', '-1', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '17', '-pix_fmt', 'yuv420p', '-threads', '2', '-movflags', '+faststart', '-progress', 'pipe:1', '-nostats', str(temp)]
    # In Quick mode stop after one frame beyond the permitted duration if metadata is wrong.
    # The existing validator rejects that output; no silently truncated analysis is published.
    if mode == 'quick':
        cmd[-1:-1] = ['-frames:v', str(math.floor(8*rate)+1)]
    progress(f'Converting video to 720p at {float(rate):.2f} FPS')
    try:
        with tempfile.TemporaryFile() as errors:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors, text=True, encoding='utf-8', errors='replace') as proc:
                last = 0.0
                try:
                    for line in proc.stdout:
                        if not line.startswith('out_time_us='): continue
                        try: elapsed = int(line.split('=',1)[1])/1e6
                        except ValueError: continue
                        if time.monotonic()-last >= 2:
                            status = f'Preparing video — {min(99, max(0,int(elapsed/duration*100)))}%' if duration else f'Preparing video — {max(0,int(elapsed))} seconds converted'
                            progress(status); last = time.monotonic()
                    rc = proc.wait()
                finally:
                    if proc.poll() is None: proc.kill(); proc.wait()
            if rc:
                errors.seek(0,2); errors.seek(max(0,errors.tell()-4096)); detail=errors.read().decode('utf-8','replace').strip()
                raise ValueError('Video conversion failed. '+detail)
        info = validate(temp)
        if info['width'] != 1280 or info['height'] != 720 or abs(info['fps']-float(rate)) > .05:
            raise ValueError('Normalized video metadata failed validation.')
        # Container duration can include longer audio; compare only when plausible and no audio trimming was requested.
        if duration is not None and info['duration'] < duration-max(1.0, duration*.02):
            raise ValueError('Converted video is unexpectedly shorter than input; analysis withheld. Check the source video.')
        temp.replace(dest)
        progress('Video ready — starting cricket analysis')
        return dest
    finally:
        temp.unlink(missing_ok=True)

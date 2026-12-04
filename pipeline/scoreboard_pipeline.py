"""Consolidated OCR and score-event stage, derived from cricket_pipeline_source.ipynb.
Development version: external innings boundaries and reversals remain explicit inputs.
No model loading or inference at import time.
"""
import cv2
import numpy as np
import pandas as pd
import re, math, pickle, os, tempfile, hashlib
from pathlib import Path
from collections import Counter
from bisect import bisect_right

SCORE_PATTERN = re.compile(r"(?<![\d.])(\d{1,3})\s*[-/–—]\s*(\d{1,3})(?![\d.])")
OVERS_PATTERN = re.compile(r"^\s*(\d{1,3})\.([0-5])(?!\d)")


# Original notebook cell index 17 (zero-based)
def box_distance(a, b):
    dx = max(a['x1'] - b['x2'], b['x1'] - a['x2'], 0)
    dy = max(a['y1'] - b['y2'], b['y1'] - a['y2'], 0)
    scale = max(a['y2'] - a['y1'], b['y2'] - b['y1'], 1)
    return np.hypot(dx, dy) / scale

# Original notebook cell index 17 (zero-based)
def rank_team_scores(rows):
    candidates = []
    median_height = max(rows['height'].median(), 0.001)
    for idx, row in rows.iterrows():
        text = str(row['text']).strip()
        for match in SCORE_PATTERN.finditer(text):
            a = int(match.group(1))
            b = int(match.group(2))
            if not (a <= 10 or b <= 10):
                continue
            standalone = float(SCORE_PATTERN.fullmatch(text) is not None)
            prominence = min(row['height'] / median_height, 2.0) / 2.0
            confidence = float(row['confidence'])
            overs_proximity = 0.0
            team_proximity = 0.0
            for other_idx, other in rows.iterrows():
                if idx == other_idx:
                    continue
                other_text = str(other['text']).strip().upper()
                distance = box_distance(row, other)
                proximity = np.exp(-distance)
                if OVERS_PATTERN.match(other_text):
                    overs_proximity = max(overs_proximity, proximity)
                if re.fullmatch('[A-Z]{2,12}', other_text):
                    if other_text not in {'OVERS', 'TARGET', 'LIVE', 'RATE', 'THIS', 'OVER'}:
                        team_proximity = max(team_proximity, proximity)
            penalty = 0.0
            if re.search('\\b(TARGET|NEED|RPO|RRR|RUN RATE|PROJECTED)\\b', text.upper()):
                penalty += 2.0
            if re.search('[A-Za-z]+\\s+\\d{1,3}[-/]\\d{1,3}\\s+\\(?\\d+\\.\\d', text):
                penalty += 1.5
            rank_score = 2.0 * standalone + 1.8 * overs_proximity + 1.0 * prominence + 0.8 * confidence + 0.5 * team_proximity - penalty
            candidates.append({'score': f'{a}-{b}', 'source_text': text, 'confidence': confidence, 'standalone': standalone, 'prominence': prominence, 'overs_proximity': overs_proximity, 'team_proximity': team_proximity, 'penalty': penalty, 'rank_score': rank_score})
    return sorted(candidates, key=lambda x: x['rank_score'], reverse=True)

# Original notebook cell index 21 (zero-based)
def vertical_overlap(a, b):
    overlap = max(0, min(a['y2'], b['y2']) - max(a['y1'], b['y1']))
    height_a = max(a['y2'] - a['y1'], 1)
    height_b = max(b['y2'] - b['y1'], 1)
    return overlap / min(height_a, height_b)

# Original notebook cell index 22 (zero-based)
def rank_team_scores_v2(rows):
    candidates = rank_team_scores(rows)
    for candidate in candidates:
        source_rows = rows[rows['text'].astype(str).str.strip() == candidate['source_text']]
        aligned_overs = 0.0
        fallback_overs = 0.0
        for idx, row in source_rows.iterrows():
            for other_idx, other in rows.iterrows():
                if idx == other_idx:
                    continue
                other_text = str(other['text']).strip()
                if not OVERS_PATTERN.match(other_text):
                    continue
                distance = box_distance(row, other)
                proximity = np.exp(-distance)
                alignment = vertical_overlap(row, other)
                if alignment >= 0.5:
                    aligned_overs = max(aligned_overs, proximity)
                else:
                    fallback_overs = max(fallback_overs, proximity)
        base_rank = candidate['rank_score'] - 1.8 * candidate['overs_proximity']
        overs_evidence = 2.4 * aligned_overs if aligned_overs > 0 else 0.4 * fallback_overs
        candidate['aligned_overs'] = aligned_overs
        candidate['fallback_overs'] = fallback_overs
        candidate['old_rank_score'] = candidate['rank_score']
        candidate['rank_score'] = base_rank + overs_evidence
    return sorted(candidates, key=lambda x: x['rank_score'], reverse=True)

# Original notebook cell index 26 (zero-based)
def resolve_score_format(raw_score, known_format=None):
    result = {'raw_score': raw_score, 'runs': None, 'wickets': None, 'format': 'Unknown', 'status': 'Invalid', 'possible_scores': []}
    match = re.fullmatch('\\s*(\\d{1,3})\\s*[-/–—]\\s*(\\d{1,3})\\s*', str(raw_score))
    if not match:
        return result
    a, b = map(int, match.groups())
    possibilities = []
    if 0 <= b <= 10:
        possibilities.append({'runs': a, 'wickets': b, 'format': 'R-W'})
    if 0 <= a <= 10:
        possibilities.append({'runs': b, 'wickets': a, 'format': 'W-R'})
    result['possible_scores'] = possibilities
    if not possibilities:
        return result
    if known_format in ['R-W', 'W-R']:
        for candidate in possibilities:
            if candidate['format'] == known_format:
                result.update(candidate)
                result['status'] = 'Resolved from context'
                return result
        result['status'] = 'Format conflict'
        return result
    if len(possibilities) == 1:
        result.update(possibilities[0])
        result['status'] = 'Resolved'
        return result
    if a == b:
        result['runs'] = a
        result['wickets'] = b
        result['status'] = 'Values resolved'
        return result
    result['status'] = 'Ambiguous'
    return result

# Original notebook cell index 29 (zero-based)
def infer_sequence_format(raw_scores, min_support=2):
    evidence = set()
    previous_format = None
    consecutive = 0
    for raw_score in raw_scores:
        result = resolve_score_format(raw_score)
        current_format = result['format']
        if current_format not in ['R-W', 'W-R']:
            previous_format = None
            consecutive = 0
            continue
        if current_format == previous_format:
            consecutive += 1
        else:
            consecutive = 1
        previous_format = current_format
        if consecutive >= min_support:
            evidence.add(current_format)
    if len(evidence) == 1:
        return next(iter(evidence))
    return None

# Original notebook cell index 70 (zero-based)
def format_aware_selection(record, known_format):
    result = record.copy()
    result['original_score'] = record['raw_score']
    result['selection_reason'] = 'Unchanged'
    if record['status'] != 'Provisional':
        return result
    original = resolve_score_format(record['raw_score'], known_format=known_format)
    if original['runs'] is not None:
        return result
    alternatives = []
    for candidate in dict.fromkeys(record['candidates']):
        resolved = resolve_score_format(candidate, known_format=known_format)
        independent = resolve_score_format(candidate)
        if resolved['runs'] is not None and independent['format'] == known_format:
            standalone = any((re.sub('\\s+', '', str(text)) == candidate for text in record['ocr_text']))
            if standalone:
                alternatives.append(candidate)
    if len(alternatives) == 1:
        result['raw_score'] = alternatives[0]
        result['status'] = 'Provisional'
        result['rank_score'] = None
        result['margin'] = None
        result['selection_reason'] = 'Recovered compatible candidate'
    else:
        result['raw_score'] = None
        result['status'] = 'Ambiguous' if len(alternatives) > 1 else 'Missing'
        result['rank_score'] = None
        result['margin'] = None
        result['selection_reason'] = 'Multiple compatible alternatives' if len(alternatives) > 1 else 'Rejected incompatible candidate'
    return result

# Original notebook cell index 58 (zero-based)
def prepare_temporal_observations(records, score_format):
    observations = []
    for record in sorted(records, key=lambda x: x['timestamp']):
        raw_score = record['raw_score'] if record['status'] == 'Provisional' else None
        resolved = resolve_score_format(raw_score, known_format=score_format)
        observations.append({'timestamp': record['timestamp'], 'runs': resolved['runs'], 'wickets': resolved['wickets']})
    return observations

# Original notebook cell index 31 (zero-based)
def stabilize_scores(observations, min_confirmations=3, max_gap=1.5):
    stable = []
    previous_score = None
    previous_time = None
    count = 0
    first_seen = None
    for obs in observations:
        timestamp = obs['timestamp']
        runs = obs['runs']
        wickets = obs['wickets']
        if runs is None or wickets is None:
            previous_score = None
            previous_time = None
            count = 0
            continue
        current_score = (runs, wickets)
        continuous = previous_time is not None and 0 < timestamp - previous_time <= max_gap
        if current_score == previous_score and continuous:
            count += 1
        else:
            previous_score = current_score
            first_seen = timestamp
            count = 1
        previous_time = timestamp
        if count == min_confirmations:
            stable.append({'timestamp': first_seen, 'confirmed_at': timestamp, 'runs': runs, 'wickets': wickets, 'support': count})
    return stable

# Original notebook cell index 59 (zero-based)
def track_wickets_v3(stable_scores, verified_boundaries=(), verified_reversals=()):
    events = []
    logs = []
    boundaries = sorted(verified_boundaries)
    reversals = {round(t, 3) for t in verified_reversals}
    previous = None
    innings = None
    blocked = False
    for current in stable_scores:
        t = current['timestamp']
        r2 = current['runs']
        w2 = current['wickets']
        current_innings = 1 + bisect_right(boundaries, t)
        if current_innings != innings:
            if innings is not None:
                logs.append({'timestamp': t, 'reason': 'Verified innings transition'})
            innings = current_innings
            previous = current
            blocked = False
            continue
        if blocked:
            continue
        r1 = previous['runs']
        w1 = previous['wickets']
        if (r1, w1) == (r2, w2):
            continue
        matching_events = [e for e in events if e['innings'] == innings and e['wickets_after'] == w1 and (e['wickets_before'] == w2) and (e['status'] != 'Cancelled')]
        if w2 < w1 and round(t, 3) in reversals:
            if matching_events:
                matching_events[-1]['status'] = 'Cancelled'
                matching_events[-1]['cancelled_at'] = t
            logs.append({'timestamp': t, 'reason': 'Verified wicket reversal'})
            previous = current
            continue
        possible_reset = r2 < r1 and w2 < w1 and (r2 <= 30) and (w2 <= 2) and (r1 >= 40 or w1 >= 3)
        if possible_reset:
            logs.append({'timestamp': t, 'reason': 'Possible innings transition', 'score_before': f'{r1}-{w1}', 'score_after': f'{r2}-{w2}'})
            blocked = True
            continue
        if w2 < w1:
            if matching_events:
                matching_events[-1]['status'] = 'Review'
            logs.append({'timestamp': t, 'reason': 'Possible reversal or replay'})
            continue
        if r2 < r1:
            logs.append({'timestamp': t, 'reason': 'Possible replay or score correction'})
            continue
        if w2 == w1 + 1:
            events.append({'innings': innings, 'timestamp': t, 'confirmed_at': current['confirmed_at'], 'score_before': f'{r1}-{w1}', 'score_after': f'{r2}-{w2}', 'wickets_before': w1, 'wickets_after': w2, 'status': 'Provisional', 'cancelled_at': None})
        elif w2 > w1 + 1:
            logs.append({'timestamp': t, 'reason': 'Multiple wicket increase', 'wickets_unlocalized': w2 - w1, 'score_before': f'{r1}-{w1}', 'score_after': f'{r2}-{w2}'})
        previous = current
    return (events, logs)

# Original notebook cell index 96 (zero-based)
def recover_missing_states(records, stable_scores, logs, score_format='R-W', min_support=3, window=5.0):
    recovered = []
    for log in logs:
        if log['reason'] != 'Multiple wicket increase':
            continue
        end_time = log['timestamp']
        previous_states = [s for s in stable_scores if s['timestamp'] < end_time]
        if not previous_states:
            continue
        previous = previous_states[-1]
        start_time = previous['timestamp']
        old_runs, old_wickets = map(int, log['score_before'].split('-'))
        new_runs, new_wickets = map(int, log['score_after'].split('-'))
        region = sorted([r for r in records if start_time < r['timestamp'] < end_time], key=lambda r: r['timestamp'])
        for target_wicket in range(old_wickets + 1, new_wickets):
            pending_score = None
            support_times = []
            for record in region:
                if record['status'] != 'Provisional':
                    continue
                resolved = resolve_score_format(record['raw_score'], known_format=score_format)
                runs = resolved['runs']
                wickets = resolved['wickets']
                t = record['timestamp']
                if runs is None or wickets != target_wicket or (not old_runs <= runs <= new_runs):
                    pending_score = None
                    support_times = []
                    continue
                score = (runs, wickets)
                if score != pending_score:
                    pending_score = score
                    support_times = []
                support_times.append(t)
                support_times = [x for x in support_times if t - x <= window]
                if len(support_times) >= min_support:
                    recovered.append({'timestamp': support_times[0], 'confirmed_at': t, 'runs': runs, 'wickets': wickets, 'support': len(support_times), 'recovery_method': 'Gap-tolerant stabilization'})
                    break
    return recovered

# Original notebook cell index 74 (zero-based)
def extract_match_label(texts):
    for text in texts:
        normalized = re.sub('[^A-Z]', '', str(text).upper())
        match = re.fullmatch('([A-Z]{2,4})V([A-Z]{2,4})', normalized)
        if match:
            return match.group(1) + ' v ' + match.group(2)
    return None

# Original notebook cell index 77 (zero-based)
def cluster_announcements(times, max_gap=2.0):
    clusters = []
    for t in times:
        if not clusters or t - clusters[-1]['end_time'] > max_gap:
            clusters.append({'start_time': t, 'end_time': t, 'support': 1})
        else:
            clusters[-1]['end_time'] = t
            clusters[-1]['support'] += 1
    for i, cluster in enumerate(clusters, 1):
        cluster['cluster_id'] = i
        cluster['duration'] = round(cluster['end_time'] - cluster['start_time'], 3)
    return clusters

# Original notebook cell index 103 (zero-based)
def detect_wicket_announcement_v2(texts, merged_prefixes=('PZHK', 'HKPZ')):
    for text in texts:
        normalized = re.sub('[^A-Z0-9]', '', str(text).upper())
        if normalized == 'WICKET':
            return True
        if any((normalized == prefix + 'WICKET' for prefix in merged_prefixes)):
            return True
    return False

# Original notebook cell index 108 (zero-based)
def extract_runs_only_candidates(texts, minimum_runs):
    candidates = set()
    for text in texts:
        text = str(text).strip()
        if re.fullmatch('\\d{1,3}', text):
            runs = int(text)
            if runs >= minimum_runs:
                candidates.add(runs)
    return sorted(candidates)

# Original notebook cell index 111 (zero-based)
def extract_target_runs(texts):
    for text in texts:
        match = re.search('(\\d{1,3})\\s+RUNS?\\s+TO\\s+WIN', str(text).upper())
        if match:
            return int(match.group(1))
    return None

# Original notebook cell index 111 (zero-based)
def detect_final_ball_wicket(texts):
    for i, text in enumerate(texts):
        normalized = str(text).upper().strip()
        if 'THIS OVER' not in normalized:
            continue
        ball_text = normalized.split('THIS OVER', 1)[1].strip()
        if not ball_text and i + 1 < len(texts):
            ball_text = str(texts[i + 1]).upper().strip()
        tokens = ball_text.split()
        if tokens and tokens[-1] == 'W':
            return True
    return False

# Original notebook cell index 112 (zero-based)
def validate_terminal_state(terminal_evidence_df, terminal_region, last_state, next_boundary, min_support=3, max_gap=1.5):
    if last_state['wickets'] != 9:
        return None
    valid_states = []
    for runs, group in terminal_evidence_df.groupby('runs'):
        runs = int(runs)
        if runs < last_state['runs']:
            continue
        times = sorted(set(group['timestamp']))
        streak = []
        confirmed_times = None
        for t in times:
            if streak and t - streak[-1] > max_gap:
                streak = []
            streak.append(t)
            if len(streak) >= min_support:
                confirmed_times = streak.copy()
                break
        if confirmed_times is None:
            continue
        first_seen = confirmed_times[0]
        confirmed_at = confirmed_times[-1]
        evidence_region = terminal_region[(terminal_region['timestamp'] >= first_seen) & (terminal_region['timestamp'] < next_boundary)]
        target_rows = evidence_region[evidence_region['target_runs'] == runs + 1]
        target_times = sorted(set(target_rows['timestamp']))
        wicket_rows = evidence_region[evidence_region['final_ball_wicket']]
        wicket_times = sorted(set(wicket_rows['timestamp']))
        if len(target_times) < 3:
            continue
        if len(wicket_times) < 2:
            continue
        decision_time = max(confirmed_at, target_times[2], wicket_times[1])
        valid_states.append({'timestamp': first_seen, 'confirmed_at': confirmed_at, 'runs': runs, 'wickets': 10, 'support': len(confirmed_times), 'total_score_support': len(times), 'target_support': len(target_times), 'final_ball_support': len(wicket_times), 'decision_at': decision_time, 'raw_format': 'R-only', 'recovery_method': 'Context-aware terminal score recovery'})
    if len(valid_states) == 1:
        return valid_states[0]
    return None

# Original notebook cell index 116 (zero-based)
def refine_wicket_timestamps(events, records, boundaries, score_format='R-W', min_support=2, max_gap=1.5):
    refined = []
    previous_event_times = {}
    records = sorted(records, key=lambda r: r['timestamp'])
    for event in sorted(events, key=lambda e: e['timestamp']):
        result = event.copy()
        innings = event['innings']
        event_time = event['timestamp']
        result['original_timestamp'] = event_time
        result['refined_timestamp'] = event_time
        result['refinement_support'] = 0
        result['refinement_method'] = 'Original stable score'
        lower_bound = previous_event_times.get(innings, -1)
        previous_event_times[innings] = event_time
        if event['wickets_after'] == 10:
            continue_refinement = False
        else:
            continue_refinement = event['status'] == 'Provisional'
        if not continue_refinement:
            refined.append(result)
            continue
        old_runs = int(event['score_before'].split('-')[0])
        new_runs = int(event['score_after'].split('-')[0])
        target_wickets = event['wickets_after']
        pending_score = None
        support_times = []
        for record in records:
            t = record['timestamp']
            if not lower_bound < t <= event_time:
                continue
            record_innings = 1 + bisect_right(boundaries, t)
            if record_innings != innings:
                continue
            if record['status'] != 'Provisional':
                continue
            resolved = resolve_score_format(record['raw_score'], known_format=score_format)
            runs = resolved['runs']
            wickets = resolved['wickets']
            if runs is None or wickets != target_wickets or (not old_runs <= runs <= new_runs):
                pending_score = None
                support_times = []
                continue
            score = (runs, wickets)
            if score != pending_score or (support_times and t - support_times[-1] > max_gap):
                pending_score = score
                support_times = []
            support_times.append(t)
            if len(support_times) >= min_support:
                if support_times[0] < event_time:
                    result['refined_timestamp'] = support_times[0]
                    result['refinement_support'] = len(support_times)
                    result['refinement_method'] = 'Earlier matching OCR observations'
                break
        result['timestamp_improvement'] = round(event_time - result['refined_timestamp'], 3)
        refined.append(result)
    return refined

# Original notebook cell index 36; injected model, device and temporary crop path
def process_cricket_frame(frame, scorecard_model, ocr, device='cpu', temp_crop=None):
    if temp_crop is None:
        with tempfile.TemporaryDirectory() as tmp:
            return process_cricket_frame(frame, scorecard_model, ocr, device, Path(tmp) / "score.png")
    output = {'scorecard_detected': False, 'detection_confidence': None, 'raw_score': None, 'rank_score': None, 'margin': None, 'status': 'Missing', 'ocr_text': [], 'candidates': []}
    result = scorecard_model.predict(frame, conf=0.35, imgsz=640, device=device, verbose=False)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return output
    idx = int(result.boxes.conf.argmax().item())
    x1, y1, x2, y2 = map(int, result.boxes.xyxy[idx].cpu().tolist())
    h, w = frame.shape[:2]
    x1, y1 = (max(0, x1), max(0, y1))
    x2, y2 = (min(w, x2), min(h, y2))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return output
    output['scorecard_detected'] = True
    output['detection_confidence'] = float(result.boxes.conf[idx].item())
    if not cv2.imwrite(str(temp_crop), crop):
        raise RuntimeError('Could not save scoreboard crop')
    ocr_results = list(ocr.predict(str(temp_crop)))
    ch, cw = crop.shape[:2]
    records = []
    for page in ocr_results:
        for text, conf, poly in zip(page['rec_texts'], page['rec_scores'], page['rec_polys']):
            poly = np.asarray(poly).reshape(-1, 2)
            bx1, by1 = poly.min(axis=0)
            bx2, by2 = poly.max(axis=0)
            records.append({'text': text, 'confidence': float(conf), 'x1': float(bx1), 'y1': float(by1), 'x2': float(bx2), 'y2': float(by2), 'center_x': float((bx1 + bx2) / (2 * cw)), 'center_y': float((by1 + by2) / (2 * ch)), 'width': float((bx2 - bx1) / cw), 'height': float((by2 - by1) / ch)})
            output['ocr_text'].append(text)
    if not records:
        return output
    rows = pd.DataFrame(records)
    ranked = rank_team_scores_v2(rows)
    if not ranked:
        return output
    output['candidates'] = [c['score'] for c in ranked]
    best = ranked[0]
    alternatives = [c for c in ranked if c['score'] != best['score']]
    margin = best['rank_score'] - alternatives[0]['rank_score'] if alternatives else None
    output['raw_score'] = best['score']
    output['rank_score'] = float(best['rank_score'])
    output['margin'] = float(margin) if margin is not None else None
    output['status'] = 'Ambiguous' if margin is not None and margin < 0.5 else 'Provisional'
    return output



def load_models(scorecard_path, device="cpu"):
    """Requires the same working PaddleOCR/Transformers and Ultralytics environment."""
    from paddleocr import PaddleOCR
    from ultralytics import YOLO
    if device not in ("cpu", "cuda:0"):
        raise ValueError("Use cpu or cuda:0")
    model = YOLO(str(scorecard_path))
    model.to(device)
    ocr = PaddleOCR(text_detection_model_name="PP-OCRv6_medium_det",
                    text_recognition_model_name="PP-OCRv6_medium_rec",
                    engine="transformers", device="cpu" if device == "cpu" else "gpu:0",
                    use_doc_orientation_classify=False, use_doc_unwarping=False,
                    use_textline_orientation=False)
    return model, ocr


def _atomic_pickle(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def scan_video(video_path, checkpoint_path, processor, *, model_id, sampling_fps=2.0, save_every=25, max_samples=None):
    """Resume-safe OCR scan. processor(frame) returns the notebook OCR record schema.
    model_id must identify the model weights, OCR settings and software environment.
    max_samples limits the TOTAL saved samples (use None to finish).
    """
    from tqdm.auto import tqdm
    video_path, checkpoint_path = Path(video_path), Path(checkpoint_path)
    if not math.isfinite(sampling_fps) or sampling_fps <= 0 or save_every < 1:
        raise ValueError("Invalid scan settings")
    if max_samples is not None and max_samples < 0:
        raise ValueError("Invalid sample limit")
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened(): raise RuntimeError("Cannot open source video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or count <= 0 or sampling_fps > fps: raise ValueError("Invalid video metadata or sample rate")
        schedule = [round(i * (1/sampling_fps) * fps) for i in range(math.ceil(count/fps*sampling_fps))]
        schedule = sorted(set(f for f in schedule if f < count))
        meta = dict(schema="ocr-scan-v1", video_sha256=_sha256(video_path), fps=fps,
                    total_frames=count, sampling_fps=sampling_fps, model_id=str(model_id))
        records = []
        if checkpoint_path.exists():
            with checkpoint_path.open("rb") as f: saved = pickle.load(f)
            if saved["metadata"] != meta: raise ValueError("Checkpoint configuration mismatch")
            records = saved["records"]
        if len(records)>len(schedule) or [r["frame_number"] for r in records] != schedule[:len(records)]:
            raise ValueError("Checkpoint sampling mismatch")
        limit = len(schedule) if max_samples is None else min(len(schedule), int(max_samples))
        try:
            if len(records) < limit:
                current = schedule[len(records)]
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, current): raise RuntimeError("Cannot seek")
                for target in tqdm(schedule[len(records):limit], desc="Scoreboard OCR"):
                    while current < target:
                        if not cap.grab(): raise RuntimeError(f"Decode failed at {current}")
                        current += 1
                    ok, frame = cap.read()
                    if not ok: raise RuntimeError(f"Decode failed at {current}")
                    result = processor(frame)
                    records.append({**result, "frame_number": target, "timestamp": target/fps})
                    current += 1
                    if len(records) % save_every == 0:
                        _atomic_pickle(checkpoint_path, dict(metadata=meta, records=records))
        finally:
            _atomic_pickle(checkpoint_path, dict(metadata=meta, records=records))
        return dict(records=records, metadata=meta, expected_samples=len(schedule), complete=len(records)==len(schedule))
    finally:
        cap.release()


def format_diagnostics(records):
    scores = [r.get("raw_score") if r.get("status")=="Provisional" else None for r in records]
    counts = Counter(resolve_score_format(s)["format"] for s in scores if s is not None)
    return {"counts":dict(counts), "sequence_format":infer_sequence_format(scores)}


def _terminal_recovery(corrected_df, stable, boundaries, terminal_labels):
    # Same terminal evidence rule as notebook cells 106–112; label now explicit per innings.
    recovered = []
    for i, boundary in enumerate(boundaries, 1):
        label = terminal_labels.get(i)
        if not label: continue
        start = 0 if i == 1 else boundaries[i-2]
        previous = [s for s in stable if start <= s["timestamp"] < boundary]
        if not previous: continue
        last = previous[-1]
        if last["wickets"] != 9: continue
        score = f'{last["runs"]}-{last["wickets"]}'
        rows = corrected_df[(corrected_df.timestamp>=start)&(corrected_df.timestamp<boundary)&
                            (corrected_df.raw_score==score)&(corrected_df.status=="Provisional")]
        if rows.empty: continue
        region = corrected_df[(corrected_df.timestamp>rows.timestamp.max()) & (corrected_df.timestamp<boundary)].copy()
        evidence = [{"timestamp":r.timestamp,"runs":runs} for r in region.itertuples()
                    if r.status=="Missing" and r.match_label==label
                    for runs in extract_runs_only_candidates(r.ocr_text,last["runs"])]
        region["target_runs"] = region.ocr_text.map(extract_target_runs)
        region["final_ball_wicket"] = region.ocr_text.map(detect_final_ball_wicket)
        terminal = validate_terminal_state(pd.DataFrame(evidence,columns=["timestamp","runs"]),region,last,boundary)
        if terminal is not None: recovered.append(terminal)
    return recovered


def _associate(events, clusters, boundaries):
    used = set()
    output = []
    for e in events:
        event = e.copy()
        t = event["timestamp"]
        matches = [c for c in clusters if c["cluster_id"] not in used and c["start_time"]<=t
                   and c["end_time"]>=t-6 and 1+bisect_right(boundaries,c["start_time"])==event["innings"]
                   and 1+bisect_right(boundaries,c["end_time"])==event["innings"]]
        best = min(matches,key=lambda c:max(0,t-c["end_time"]),default=None)
        if best: used.add(best["cluster_id"])
        event.update(announcement_detected=bool(best), announcement_time=best["start_time"] if best else None,
                     announcement_support=best["support"] if best else 0, announcement_cluster=best["cluster_id"] if best else None,
                     evidence_type="Score increment + announcement" if best else "Score increment only")
        output.append(event)
    return output


def build_score_events(records, *, score_format="auto", verified_boundaries=(), verified_reversals=(),
                       merged_prefixes=(), terminal_labels=None):
    """Reproduce score-event development logic, with explicit match context.
    Returns normalized R-W OCR observations for delivery_localizer, plus audit logs.
    Does not automatically certify innings transitions, reversals or original footage.
    """
    records = sorted(records,key=lambda r:r["timestamp"])
    diagnostic = format_diagnostics(records)
    if score_format=="auto": score_format=diagnostic["sequence_format"]
    if score_format not in ("R-W","W-R"):
        return dict(status="Format review required",format_diagnostics=diagnostic)
    boundaries=sorted(verified_boundaries)
    if len(set(boundaries))!=len(boundaries): raise ValueError("Duplicate innings boundaries")
    corrected = [format_aware_selection(r,score_format) for r in records]
    # Normalize for downstream fusion; preserve raw broadcast notation separately.
    for r in corrected:
        r["broadcast_score"]=r["raw_score"]
        s=resolve_score_format(r["raw_score"],score_format)
        if s["runs"] is not None: r["raw_score"]=f'{s["runs"]}-{s["wickets"]}'
        elif score_format=="W-R": r["raw_score"]=None
        r["match_label"]=extract_match_label(r["ocr_text"])
        r["wicket_announcement_v2"]=detect_wicket_announcement_v2(r["ocr_text"],merged_prefixes)
    df=pd.DataFrame(corrected,columns=None) if corrected else pd.DataFrame(columns=["timestamp","raw_score","status","ocr_text","match_label","wicket_announcement_v2"])
    observations=prepare_temporal_observations(corrected,"R-W")
    stable=stabilize_scores(observations)
    events,logs=track_wickets_v3(stable,boundaries,verified_reversals)
    missing=recover_missing_states(corrected,stable,logs,score_format="R-W")
    stable=sorted(stable+missing,key=lambda s:s["timestamp"])
    events,logs=track_wickets_v3(stable,boundaries,verified_reversals)
    clusters=cluster_announcements(sorted(df.loc[df.wicket_announcement_v2==True,"timestamp"].tolist()))
    semantic=_associate(events,clusters,boundaries)
    terminals=_terminal_recovery(df,stable,boundaries,terminal_labels or {})
    stable=sorted(stable+terminals,key=lambda s:s["timestamp"])
    events,logs=track_wickets_v3(stable,boundaries,verified_reversals)
    lookup={(e["innings"],e["timestamp"],e["wickets_after"]):e for e in semantic}
    for e in events:
        old=lookup.get((e["innings"],e["timestamp"],e["wickets_after"]),{})
        for k,default in [("announcement_detected",False),("announcement_time",None),("announcement_support",0),("announcement_cluster",None),("evidence_type","Score increment only")]: e[k]=old.get(k,default)
        terminal=next((s for s in terminals if s["timestamp"]==e["timestamp"] and e["wickets_after"]==10),None)
        e["all_out_detected"]=terminal is not None
        if terminal is not None:
            e.update(evidence_type="Terminal score + final ball + target",decision_at=terminal["decision_at"])
    refined=refine_wicket_timestamps(events,corrected,boundaries,score_format="R-W")
    # Cancelled or questionable events are retained in audit, not passed as confirmed candidates.
    eligible=[e for e in refined if e["status"]=="Provisional"]
    return dict(status="Candidate analysis complete",score_format=score_format,format_diagnostics=diagnostic,
                corrected_df=df,stable_scores=stable,recovered_states=missing,terminal_states=terminals,
                announcement_clusters=clusters,events_df=pd.DataFrame(refined),
                candidate_events_df=pd.DataFrame(eligible),logs_df=pd.DataFrame(logs))


"""Cached-evidence ADBR V3 consolidation. No video inference or reference labels.
Source: 02_PaddleOCR_Benchmark_source_only.ipynb cells 479,486-489,496-497.
Changes: explicit inputs, raw score format parameter, removed notebook IO,
empty result handling; original ranking and trimming thresholds unchanged.
Event score_before must be canonical runs-wickets, OCR raw_score in score_format.
Cross-FPS policy and upstream delivery localization not yet validated.
"""
import numpy as np
import pandas as pd
from scoreboard_pipeline import resolve_score_format

SEGMENT_COLUMNS = ['event_id','shot_id','refined_start_frame','refined_end_frame','refined_start','refined_end','original_shot_end','duration','seconds_trimmed','track_start','track_end','ranking_score','boundary_method','alternative_cut_count','visual_status']

def rank_and_refine(complete_df, windows_df, temporal_df, dense_df, ocr_df, video_info, score_format):
    if score_format not in ('R-W','W-R'):
        raise ValueError('Score format must be resolved before delivery ranking')
    complete46_df = complete_df.copy()
    temporal_windows47_df = windows_df.copy()
    temporal47_df = temporal_df.copy()
    dense_cuts47_df = dense_df.copy()
    ocr46_df = ocr_df.copy()
    info46 = dict(video_info)
    if complete46_df.empty:
        return {'segments_df': pd.DataFrame(columns=SEGMENT_COLUMNS), 'unresolved_events': [], 'cut_candidates_df': pd.DataFrame(), 'shots_df': pd.DataFrame(), 'shot_ranking_df': pd.DataFrame()}
    if temporal_windows47_df.empty:
        return {'segments_df': pd.DataFrame(columns=SEGMENT_COLUMNS), 'unresolved_events': sorted(complete46_df.event_id.unique()), 'cut_candidates_df': pd.DataFrame(), 'shots_df': pd.DataFrame(), 'shot_ranking_df': pd.DataFrame()}
    if not set(temporal_windows47_df.event_id).issubset(set(complete46_df.event_id)):
        raise ValueError('Window contains unknown event')
    if temporal47_df.duplicated(['event_id','frame_index']).any():
        raise ValueError('Duplicate observations')
    # Original notebook cell 479
    cut_candidates47 = []
    for event_id, data in dense_cuts47_df.groupby('event_id'):
        data = data.sort_values('timestamp').copy()
        scores = data['cut_score'].to_numpy()
        median = np.median(scores)
        mad = np.median(np.abs(scores - median))
        threshold = max(0.08, median + 4 * 1.4826 * mad)
        peaks = data[data['cut_score'] >= threshold].sort_values('cut_score', ascending=False)
        selected = []
        for _, peak in peaks.iterrows():
            t = float(peak['timestamp'])
            if any((abs(t - old) < 0.2 for old in selected)):
                continue
            selected.append(t)
            cut_candidates47.append({'event_id': event_id, 'frame_index': int(peak['frame_index']), 'timestamp': round(t, 3), 'cut_score': round(peak['cut_score'], 4), 'threshold': round(threshold, 4)})
    cut_candidates47_df = pd.DataFrame(cut_candidates47, columns=['event_id', 'frame_index', 'timestamp', 'cut_score', 'threshold']).sort_values(['event_id', 'timestamp'])

    # Original notebook cell 486
    FPS47 = info46['fps']
    shot_records47 = []
    for _, window in temporal_windows47_df.iterrows():
        event_id = window['event_id']
        first = int(np.floor(window['search_start'] * FPS47))
        last = int(np.ceil(window['search_end'] * FPS47))
        cuts = cut_candidates47_df.loc[cut_candidates47_df['event_id'] == event_id, 'frame_index'].astype(int).tolist()
        boundaries = sorted(set([first, last] + [c for c in cuts if first < c < last]))
        for i, (a, b) in enumerate(zip(boundaries[:-1], boundaries[1:]), 1):
            shot_records47.append({'event_id': event_id, 'shot_id': f'{event_id}_S{i:02d}', 'start_frame': a, 'end_frame': b, 'start': a / FPS47, 'end': b / FPS47, 'duration': (b - a) / FPS47, 'core_start': window['core_start'], 'core_end': window['core_end']})
    shots47_df = pd.DataFrame(shot_records47)

    # Original notebook cell 487
    FRAME_DIAG47 = np.hypot(info46['width'], info46['height'])

    def associate_ball47(data):
        nodes = []
        for row in data.to_dict('records'):
            for box in row['ball_boxes']:
                if box['confidence'] < 0.25:
                    continue
                nodes.append({'frame': int(row['frame_index']), 'time': float(row['timestamp']), 'x': float(box['center_x']), 'y': float(box['center_y']), 'confidence': float(box['confidence'])})
        nodes.sort(key=lambda n: n['frame'])
        if not nodes:
            return []
        scores = [1 + n['confidence'] for n in nodes]
        parents = [-1] * len(nodes)
        for i, current in enumerate(nodes):
            for j in range(i - 1, -1, -1):
                previous = nodes[j]
                dt = current['time'] - previous['time']
                if dt > 0.2 + 1e-06:
                    break
                if dt <= 0:
                    continue
                distance = np.hypot(current['x'] - previous['x'], current['y'] - previous['y'])
                limit = FRAME_DIAG47 * (0.025 + 1.5 * dt)
                if distance > limit:
                    continue
                candidate_score = scores[j] + 1 + current['confidence'] - 0.5 * distance / limit
                if candidate_score > scores[i]:
                    scores[i] = candidate_score
                    parents[i] = j
        hypotheses = []
        for endpoint in range(len(nodes)):
            track = []
            index = endpoint
            while index != -1:
                track.append(nodes[index])
                index = parents[index]
            track.reverse()
            strong = sum((n['confidence'] >= 0.45 for n in track))
            movement = np.hypot(np.ptp([n['x'] for n in track]), np.ptp([n['y'] for n in track]))
            hypotheses.append((strong >= 3 and movement >= 0.01 * FRAME_DIAG47, scores[endpoint], track))
        best = max(hypotheses, key=lambda h: (h[0], h[1]))
        return best[2]

    # Original notebook cell 488
    shot_tracks47 = {}
    track_records47 = []
    for _, shot in shots47_df.iterrows():
        data = temporal47_df[(temporal47_df['event_id'] == shot['event_id']) & (temporal47_df['frame_index'] >= shot['start_frame']) & (temporal47_df['frame_index'] < shot['end_frame'])].sort_values('frame_index')
        track = associate_ball47(data)
        shot_tracks47[shot['shot_id']] = track
        strong = sum((p['confidence'] >= 0.45 for p in track))
        movement = np.hypot(np.ptp([p['x'] for p in track]), np.ptp([p['y'] for p in track])) if track else 0.0
        track_records47.append({'event_id': shot['event_id'], 'shot_id': shot['shot_id'], 'start': shot['start'], 'end': shot['end'], 'track_points': len(track), 'strong_points': strong, 'track_start': track[0]['time'] if track else np.nan, 'track_end': track[-1]['time'] if track else np.nan, 'motion_pixels': movement, 'normalized_motion': movement / FRAME_DIAG47, 'pitch_frames': int(data['pitch_detected'].sum()), 'mean_track_confidence': np.mean([p['confidence'] for p in track]) if track else 0.0, 'moving_track_supported': strong >= 3 and movement >= 0.01 * FRAME_DIAG47})
    shot_evidence47_df = pd.DataFrame(track_records47)

    # Original notebook cell 489
    from scoreboard_pipeline import resolve_score_format
    ranking_records47 = []
    for _, shot in shot_evidence47_df.iterrows():
        event = complete46_df.loc[complete46_df['event_id'] == shot['event_id']].iloc[0]
        old_runs, old_wickets = map(int, event['score_before'].split('-'))
        start = float(shot['start'])
        end = float(shot['end'])
        core_start = float(event['delivery_start'])
        core_end = float(event['delivery_end'])
        anchor = float(event['event_timestamp'])
        context = ocr46_df[(ocr46_df['timestamp'] >= start - 0.6) & (ocr46_df['timestamp'] < min(end + 0.6, anchor))]
        pre_support = 0
        for row in context.to_dict('records'):
            if row['status'] != 'Provisional':
                continue
            score = resolve_score_format(row['raw_score'], known_format=score_format)
            if score['wickets'] == old_wickets and score['runs'] == old_runs:
                pre_support += 1
        overlap = max(0, min(end, core_end) - max(start, core_start))
        core_support = overlap / (core_end - core_start)
        ball_score = min(shot['strong_points'], 10) / 10
        if not shot['moving_track_supported']:
            ball_score *= 0.3
        pitch_score = min(shot['pitch_frames'], 15) / 15
        ocr_score = min(pre_support, 4) / 4
        ranking_score = 40 * ball_score + 20 * pitch_score + 25 * ocr_score + 15 * core_support
        ranking_records47.append({**shot.to_dict(), 'ocr_pre_support': pre_support, 'core_overlap': core_support, 'ranking_score': ranking_score, 'before_wicket_anchor': start < anchor, 'potential_recovery': end <= core_start})
    shot_ranking47_df = pd.DataFrame(ranking_records47)
    shot_ranking47_df = shot_ranking47_df.sort_values(['event_id', 'ranking_score'], ascending=[True, False])
    shot_ranking47_df['rank'] = shot_ranking47_df.groupby('event_id').cumcount() + 1

    # Original notebook cell 496
    eligible48_df = shot_ranking47_df[shot_ranking47_df['moving_track_supported'] & (shot_ranking47_df['ocr_pre_support'] > 0) & shot_ranking47_df['before_wicket_anchor']].copy()
    selected48_df = eligible48_df.sort_values(['event_id', 'ranking_score'], ascending=[True, False]).drop_duplicates('event_id').merge(shots47_df[['shot_id', 'start_frame', 'end_frame']], on='shot_id', validate='one_to_one').reset_index(drop=True)
    unresolved48 = sorted(set(complete46_df['event_id']) - set(selected48_df['event_id']))
    if selected48_df.empty:
        return {'segments_df': pd.DataFrame(columns=SEGMENT_COLUMNS), 'unresolved_events': unresolved48, 'cut_candidates_df': cut_candidates47_df, 'shots_df': shots47_df, 'shot_ranking_df': shot_ranking47_df}

    # Original notebook cell 497
    boundary_records48 = []
    for _, shot in selected48_df.iterrows():
        event_id = shot['event_id']
        a = int(shot['start_frame'])
        b = int(shot['end_frame'])
        start = a / FPS47
        end = b / FPS47
        track_end = float(shot['track_end'])
        data = temporal47_df[(temporal47_df['event_id'] == event_id) & (temporal47_df['frame_index'] >= a) & (temporal47_df['frame_index'] < b)].sort_values('timestamp')
        dense = dense_cuts47_df[dense_cuts47_df['event_id'] == event_id].copy()
        peaks = dense[(dense['timestamp'] > track_end + 0.12) & (dense['timestamp'] < end - 0.4) & (dense['cut_score'] >= 0.1)]
        candidates = []
        for _, peak in peaks.iterrows():
            t = float(peak['timestamp'])
            before = data[(data['timestamp'] >= t - 0.5) & (data['timestamp'] < t)]
            after = data[(data['timestamp'] >= t) & (data['timestamp'] < t + 0.6)]
            pitch_before = int((before['pitch_confidence'] >= 0.5).sum())
            pitch_after = int((after['pitch_confidence'] >= 0.5).sum())
            local = dense[dense['timestamp'].between(t - 0.3, t + 0.3)]
            prominence = float(peak['cut_score']) - float(local['cut_score'].median())
            if len(before) >= 5 and len(after) >= 6 and (pitch_before >= 3) and (pitch_after <= 1) and (prominence >= 0.04):
                candidates.append({'frame': int(peak['frame_index']), 'timestamp': t, 'cut_score': float(peak['cut_score']), 'prominence': prominence, 'pitch_before': pitch_before, 'pitch_after': pitch_after})
        if candidates:
            best = max(candidates, key=lambda x: x['prominence'])
            final_end_frame = best['frame']
            method = 'Pitch-assisted cut candidate'
        else:
            final_end_frame = b
            method = 'Original shot boundary retained'
        final_end = final_end_frame / FPS47
        boundary_records48.append({'event_id': event_id, 'shot_id': shot['shot_id'], 'refined_start_frame': a, 'refined_end_frame': final_end_frame, 'refined_start': start, 'refined_end': final_end, 'original_shot_end': end, 'duration': final_end - start, 'seconds_trimmed': end - final_end, 'track_start': shot['track_start'], 'track_end': track_end, 'ranking_score': shot['ranking_score'], 'boundary_method': method, 'alternative_cut_count': len(candidates), 'visual_status': 'Review required'})
    refined48_df = pd.DataFrame(boundary_records48)

    if not refined48_df.empty:
        assert not refined48_df.event_id.duplicated().any()
        assert (refined48_df.refined_end_frame > refined48_df.refined_start_frame).all()
        assert (refined48_df.refined_start_frame >= 0).all()
        assert (refined48_df.refined_end_frame <= info46['frames']).all()
        refined48_df['track_preserved'] = (refined48_df.refined_start <= refined48_df.track_start) & (refined48_df.refined_end > refined48_df.track_end)
        assert refined48_df.track_preserved.all()
    return {'segments_df': refined48_df, 'unresolved_events': unresolved48, 'cut_candidates_df': cut_candidates47_df, 'shots_df': shots47_df, 'shot_ranking_df': shot_ranking47_df}

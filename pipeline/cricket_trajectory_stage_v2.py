"""Recovered Match 03 tracking V3, THR V1, TFIS V2 and bounce V1.
Source: 02_PaddleOCR_Benchmark_source_only.ipynb cells 564, 625, 627, 629 (zero-based).
V2 adapts temporal thresholds to native constant-FPS frames.
Spatial size remains fixed at 1280x720; observation support counts are unchanged.
No model inference, manual reference or interpolation is used.
"""
import numpy as np
import pandas as pd

REFERENCE_FPS = 30.0


def temporal_policy(fps):
    """Convert inclusive temporal bounds to integer native-frame differences.

    Lower bounds use ceil; upper bounds use floor. No resampling.
    Observation counts remain counts (not durations).
    """
    fps = float(fps)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be finite and positive")
    def lower(n):
        return int(np.ceil(n * fps / REFERENCE_FPS - 1e-9))
    def upper(n):
        return int(np.floor(n * fps / REFERENCE_FPS + 1e-9))
    policy = dict(
        fps=fps,
        tracking_max_gap=upper(6),
        thr_min_separation=lower(15),
        tfis_split_min_gap=lower(4),
        tfis_restore_min_gap=lower(4),
        tfis_restore_max_gap=upper(6),
        bounce_min_gap=lower(2),
        bounce_max_gap=upper(4),
        bounce_nms_max_gap=upper(2),
        skipped_frame_penalty_scale=REFERENCE_FPS/fps,
    )
    if (policy['tracking_max_gap'] < 1 or
        policy['bounce_min_gap'] > policy['bounce_max_gap'] or
        policy['tfis_restore_min_gap'] > policy['tfis_restore_max_gap']):
        raise ValueError("FPS too low for these temporal windows")
    return policy


TRACK_CONFIG51 = {
    "minimum_confidence": 0.15,
    "strong_confidence": 0.45,
    "maximum_gap_frames": 6,
    "minimum_points": 4,
    "minimum_strong_points": 3,
    "minimum_motion_ratio": 0.015,
    "beam_width": 12,
    "maximum_hypotheses": 3
}

DIAG51 = np.hypot(1280, 720)

def track_ball_v3(data, policy):

    fps = policy["fps"]

    nodes = []

    for row in data.to_dict("records"):

        for box in row["ball_boxes"]:

            confidence = float(box["confidence"])

            if confidence < TRACK_CONFIG51[
                "minimum_confidence"
            ]:
                continue

            nodes.append({
                "frame": int(row["frame_index"]),
                "time": float(row["timestamp"]),
                "x": float(box["center_x"]),
                "y": float(box["center_y"]),
                "confidence": confidence,
                "origin": row["frame_origin"]
            })

    nodes.sort(key=lambda p: p["frame"])

    if not nodes:
        return []

    xy = np.array([
        [p["x"], p["y"]] for p in nodes
    ])

    paths = []

    for i, current in enumerate(nodes):

        reward = 0.5 + current["confidence"]

        candidates = [(reward, (i,))]

        for j in range(i - 1, -1, -1):

            previous = nodes[j]

            gap = current["frame"] - previous["frame"]

            if gap > policy["tracking_max_gap"]:
                break

            if gap <= 0:
                continue

            dt = gap / fps

            distance = np.linalg.norm(
                xy[i] - xy[j]
            )

            motion_limit = DIAG51 * (
                0.012 + 1.8 * dt
            )

            if distance > motion_limit:
                continue

            for old_score, old_path in paths[j]:

                # Penalize skipped source frames
                penalty = 0.18 * (gap - 1) * policy["skipped_frame_penalty_scale"]

                # Weak penalty for stationary objects
                if distance < 2:
                    penalty += 0.35

                if len(old_path) >= 2:

                    k = old_path[-2]

                    old_dt = (
                        nodes[j]["frame"]
                        - nodes[k]["frame"]
                    ) / fps

                    if old_dt > 0:

                        velocity = (
                            xy[j] - xy[k]
                        ) / old_dt

                        predicted = xy[j] + velocity * dt

                        error = np.linalg.norm(
                            xy[i] - predicted
                        )

                        tolerance = DIAG51 * (
                            0.012 + 0.50 * dt
                        )

                        # Soft motion penalty
                        # Preserve possible bounce/impact
                        penalty += min(
                            2.2,
                            0.8 * error / tolerance
                        )

                score = old_score + reward - penalty

                candidates.append((
                    score,
                    old_path + (i,)
                ))

        candidates.sort(
            key=lambda z: z[0],
            reverse=True
        )

        paths.append(
            candidates[:TRACK_CONFIG51["beam_width"]]
        )

    hypotheses = []

    for candidates in paths:

        for score, path in candidates:

            if len(path) < TRACK_CONFIG51["minimum_points"]:
                continue

            track = [nodes[i] for i in path]

            strong = sum(
                p["confidence"] >=
                TRACK_CONFIG51["strong_confidence"]

                for p in track
            )

            movement = np.hypot(
                np.ptp([p["x"] for p in track]),
                np.ptp([p["y"] for p in track])
            )

            if strong < TRACK_CONFIG51[
                "minimum_strong_points"
            ]:
                continue

            if movement < (
                DIAG51 *
                TRACK_CONFIG51["minimum_motion_ratio"]
            ):
                continue

            hypotheses.append((score, path))

    hypotheses.sort(
        key=lambda z: z[0],
        reverse=True
    )

    selected = []

    for score, path in hypotheses:

        duplicate = False

        for old in selected:

            a = set(path)
            b = set(old["node_ids"])

            similarity = len(a & b) / len(a | b)

            if similarity >= 0.75:
                duplicate = True
                break

        if duplicate:
            continue

        selected.append({
            "score": score,
            "node_ids": path,
            "track": [nodes[i] for i in path]
        })

        if len(selected) >= TRACK_CONFIG51[
            "maximum_hypotheses"
        ]:
            break

    return selected

THR_CONFIG54 = {
    "minimum_score_ratio": 0.65,
    "minimum_temporal_separation": 15,
    "minimum_points": 5,
    "minimum_strong_points": 3,
    "strong_confidence": 0.45,
    "minimum_movement_px": 20
}

def track_metrics54(track):

    if not track:
        return {
            "points": 0,
            "strong_points": 0,
            "movement": 0
        }

    return {
        "points": len(track),

        "strong_points": sum(
            p["confidence"] >= 0.45
            for p in track
        ),

        "movement": float(np.hypot(
            np.ptp([p["x"] for p in track]),
            np.ptp([p["y"] for p in track])
        ))
    }

def recover_hypothesis54(hypotheses, policy):

    if not hypotheses:
        return [], None, "No hypothesis"

    primary = hypotheses[0]
    primary_track = primary["track"]

    eligible = []

    for rank, hypothesis in enumerate(
        hypotheses[1:], 2
    ):

        track = hypothesis["track"]

        if not track:
            continue

        metrics = track_metrics54(track)

        separation = (
            primary_track[0]["frame"]
            - track[-1]["frame"]
        )

        score_ratio = (
            hypothesis["score"]
            / max(primary["score"], 1e-9)
        )

        if (
            separation >= policy["thr_min_separation"]

            and score_ratio >= THR_CONFIG54[
                "minimum_score_ratio"
            ]

            and metrics["points"] >= 5

            and metrics["strong_points"] >= 3

            and metrics["movement"] >= 20
        ):

            eligible.append((rank, hypothesis))

    if not eligible:

        return primary_track, 1, "Primary retained"

    eligible.sort(
        key=lambda item: (
            item[1]["track"][0]["frame"],
            -item[1]["score"]
        )
    )

    rank, selected = eligible[0]

    return (
        selected["track"],
        rank,
        "Earlier supported hypothesis recovered"
    )

def split_sections54(track, policy):

    if not track:
        return []

    sections = [[track[0]]]

    for a, b in zip(track[:-1], track[1:]):

        if b["frame"] - a["frame"] >= policy["tfis_split_min_gap"]:
            sections.append([b])

        else:
            sections[-1].append(b)

    return sections

def supported_section54(section):

    metrics = track_metrics54(section)

    return (
        metrics["points"] >= 5
        and metrics["strong_points"] >= 3
        and metrics["movement"] >= 20
    )

def select_flight54(track, policy):

    sections = split_sections54(track, policy)

    selected_index = next(
        (
            i for i, section in enumerate(sections)
            if supported_section54(section)
        ),
        None
    )

    if selected_index is None:
        return [], 0, "Unresolved"

    selected = sections[selected_index].copy()

    restored_points = 0

    # Consider only the immediately preceding section.

    if selected_index > 0:

        previous = sections[selected_index - 1]

        gap = (
            selected[0]["frame"]
            - previous[-1]["frame"]
        )

        strong = all(
            p["confidence"] >= 0.45
            for p in previous
        )

        distance = np.hypot(
            selected[0]["x"] - previous[-1]["x"],
            selected[0]["y"] - previous[-1]["y"]
        )

        motion_limit = np.hypot(1280, 720) * (
            0.012 + 1.8 * gap / policy["fps"]
        )

        if (
            2 <= len(previous) <= 4
            and strong
            and policy["tfis_restore_min_gap"] <= gap <= policy["tfis_restore_max_gap"]
            and distance <= motion_limit
        ):

            restored_points = len(previous)

            selected = previous + selected

    return (

        selected,

        restored_points,

        "Incoming context restored"
        if restored_points else "Supported section"
    )

def estimate_bounce54(event_id, track, exact_repeats54, near_repeats54, policy):

    usable = [
        p for p in track

        if (event_id, p["frame"])
        not in exact_repeats54
    ]

    candidates = []

    for i, b in enumerate(usable):

        before = [
            p for p in usable[:i]

            if policy["bounce_min_gap"] <= b["frame"] - p["frame"] <= policy["bounce_max_gap"]
        ]

        after = [
            p for p in usable[i+1:]

            if policy["bounce_min_gap"] <= p["frame"] - b["frame"] <= policy["bounce_max_gap"]
        ]

        if not before or not after:
            continue

        a = before[0]
        c = after[-1]

        pa = np.array([a["x"], a["y"]])
        pb = np.array([b["x"], b["y"]])
        pc = np.array([c["x"], c["y"]])

        incoming = pb - pa
        outgoing = pc - pb

        d1 = np.linalg.norm(incoming)
        d2 = np.linalg.norm(outgoing)

        if min(d1, d2) < 3:
            continue

        cosine = np.dot(
            incoming, outgoing
        ) / (d1 * d2)

        angle = float(np.degrees(
            np.arccos(np.clip(cosine, -1, 1))
        ))

        if angle < 25:
            continue

        confidence = np.mean([
            a["confidence"],
            b["confidence"],
            c["confidence"]
        ])

        score = (
            0.70 * angle / 180
            + 0.30 * confidence
        )

        candidates.append({

            "event_id": event_id,

            "candidate_frame": b["frame"],

            "timestamp": b["time"],

            "x": b["x"],
            "y": b["y"],

            "before_frame": a["frame"],
            "after_frame": c["frame"],

            "direction_change_deg": angle,

            "vertical_reversal": bool(
                incoming[1] * outgoing[1] < 0
            ),

            "mean_confidence": confidence,

            "possible_near_repeat": (
                (event_id, b["frame"])
                in near_repeats54
            ),

            "score": float(score)
        })

    candidates.sort(
        key=lambda r: r["score"],
        reverse=True
    )

    selected = []

    for candidate in candidates:

        if any(
            abs(
                candidate["candidate_frame"]
                - old["candidate_frame"]
            ) <= policy["bounce_nms_max_gap"]

            for old in selected
        ):
            continue

        selected.append(candidate)

        if len(selected) == 3:
            break

    for rank, candidate in enumerate(selected, 1):

        candidate["rank"] = rank

    return selected

def run_trajectory_stage(detections, repeat_audit, *, fps, width, height):
    """Run at the native constant source FPS, without interpolation or resampling."""
    if (width, height) != (1280, 720):
        raise ValueError("V2 requires 1280x720; spatial scaling is not validated")
    policy = temporal_policy(fps)
    required = {"event_id", "frame_index", "timestamp", "ball_boxes", "frame_origin"}
    if not required.issubset(detections.columns):
        raise ValueError(f"Missing detection columns: {required-set(detections.columns)}")
    if detections.duplicated(["event_id", "frame_index"]).any():
        raise ValueError("Duplicate event/frame observations")
    required_repeat = {"event_id", "current_frame", "exact_repeat", "possible_near_repeat"}
    if not required_repeat.issubset(repeat_audit.columns):
        raise ValueError(f"Missing repeat columns: {required_repeat-set(repeat_audit.columns)}")
    exact = {(r["event_id"], int(r["current_frame"])) for r in repeat_audit[repeat_audit["exact_repeat"].astype(bool)].to_dict("records")}
    near = {(r["event_id"], int(r["current_frame"])) for r in repeat_audit[repeat_audit["possible_near_repeat"].astype(bool)].to_dict("records")}
    result = {key: {} for key in ("track_hypotheses", "tracks", "recovered_tracks", "flight_candidates", "bounce_candidates", "decisions")}
    for event_id, data in detections.groupby("event_id"):
        # Preserve original within-frame box order and stable frame sorting in V3.
        hypotheses = track_ball_v3(data, policy)
        primary = hypotheses[0]["track"] if hypotheses else []
        recovered, rank, reason = recover_hypothesis54(hypotheses, policy)
        flight, restored, status = select_flight54(recovered, policy)
        bounce = estimate_bounce54(event_id, flight, exact, near, policy)
        for key, value in zip(("track_hypotheses", "tracks", "recovered_tracks", "flight_candidates", "bounce_candidates"), (hypotheses, primary, recovered, flight, bounce)):
            result[key][event_id] = value
        result["decisions"][event_id] = dict(selected_hypothesis=rank, recovery_reason=reason, restored_points=restored, flight_status=status)
    return result


def equivalent(a, b):
    """Compare nested saved observations, preserving order and identities."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return isinstance(a, (bool, np.bool_)) and isinstance(b, (bool, np.bool_)) and bool(a) == bool(b)
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        return int(a) == int(b)
    if isinstance(a, (float, np.floating, int, np.integer)) and isinstance(b, (float, np.floating, int, np.integer)):
        return bool(np.isclose(a, b, atol=1e-8, rtol=0, equal_nan=True))
    return bool(a == b)


"""Read-only calibration pilot using CricketVisionAI v2.0-rc2 conditional_pitch_worker.py.
Original geometry functions retained from teammate release; local clip adapter added.
No application integration, no physical ground-contact verification.
"""
import argparse, csv, json, math, hashlib
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np

WORLD = np.float32([[-1.32, 1.22], [1.32, 1.22], [1.32, 18.9], [-1.32, 18.9]])

SETTINGS = [(165, 105), (170, 105), (175, 105), (180, 105), (175, 85), (175, 95), (175, 115)]

def extract_pairs(frame, threshold, saturation):
    h, w = frame.shape[:2]
    scale = w / 1280
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white = np.uint8((gray > threshold) & (hsv[:, :, 1] < saturation))
    lines = cv2.HoughLinesP(white * 255, 1, np.pi / 360, max(8, round(10 * scale)), minLineLength=max(10, round(15 * scale)), maxLineGap=max(2, round(4 * scale)))
    if lines is None:
        return ([], [])
    segments = []
    for x, y, X, Y in lines[:, 0].astype(float):
        if y > Y:
            x, y, X, Y = (X, Y, x, y)
        dy = Y - y
        if not (0.02 * h <= dy <= 0.13 * h and abs(X - x) <= 0.28 * dy):
            continue
        if not (0.12 * w <= (x + X) / 2 <= 0.88 * w and 0.18 * h <= y and (Y <= 0.9 * h)):
            continue
        slope = (X - x) / dy

        def extend(start, direction):
            end = start
            for yy in range(round(start) + direction, round(start) + direction * (round(0.025 * h) + 1), direction):
                if not 0 <= yy < h:
                    break
                xx = round(x + slope * (yy - y))
                r = max(2, round(3 * scale))
                if not r <= xx < w - r:
                    break
                if white[yy, xx - r:xx + r + 1].sum() >= 2:
                    end = yy
                if abs(yy - end) > 2:
                    break
            return end
        y0 = extend(y, -1)
        y1 = extend(Y, 1)
        segments.append((x + slope * (y0 - y), y0, x + slope * (y1 - y), y1, y1 - y0))

    def pairs(far):
        found = []
        for left in segments:
            for right in segments:
                if left[0] >= right[0] or left[2] >= right[2]:
                    continue
                a = np.array(left[2:4] if far else left[:2])
                b = np.array(right[2:4] if far else right[:2])
                width = b[0] - a[0]
                mid = (a + b) / 2
                if not (0.13 * w <= width <= 0.48 * w and 0.3 * w <= mid[0] <= 0.7 * w and (abs(a[1] - b[1]) <= 0.009 * h)):
                    continue
                if far:
                    if not 0.18 * h <= mid[1] <= 0.66 * h:
                        continue
                elif not 0.5 * h <= mid[1] <= 0.88 * h:
                    continue
                if left[2] - left[0] > 2 * scale or right[2] - right[0] < -2 * scale:
                    continue
                if min(left[4], right[4]) / max(left[4], right[4]) < 0.5:
                    continue
                score = left[4] + right[4] - 3 * abs(a[1] - b[1])
                found.append((score, a, b))
        return sorted(found, key=lambda item: item[0], reverse=True)[:100]
    return (pairs(True), pairs(False))

def propose(frame, threshold, saturation):
    h, w = frame.shape[:2]
    far, near = extract_pairs(frame, threshold, saturation)
    proposals = []
    for sf, a, b in far:
        for sn, d, c in near:
            fw = b[0] - a[0]
            nw = c[0] - d[0]
            gap = (c[1] + d[1] - a[1] - b[1]) / 2
            if not (0.22 * h <= gap <= 0.65 * h and 1.08 <= nw / fw <= 2.3):
                continue
            if d[0] > a[0] + 0.03 * w or c[0] < b[0] - 0.03 * w:
                continue
            if abs((a[0] + b[0] - c[0] - d[0]) / 2) > 0.08 * w:
                continue
            points = np.float32([a, b, c, d])
            if not cv2.isContourConvex(points):
                continue
            proposals.append((sf + sn, points))
    if not proposals:
        return None
    proposals.sort(key=lambda item: item[0], reverse=True)
    best = proposals[0][1]
    for score, candidate in proposals[1:]:
        if score < proposals[0][0] * 0.95:
            break
        difference = np.max(np.linalg.norm(candidate - best, axis=1))
        if difference > 0.012 * w:
            return None
    return best

def consensus(proposals, width):
    if len(proposals) < 2:
        return (None, [])
    proposals = np.asarray(proposals)
    tolerance = max(4, 0.0065 * width)
    groups = []
    for i in range(len(proposals)):
        errors = np.linalg.norm(proposals - proposals[i], axis=2).max(axis=1)
        groups.append(np.flatnonzero(errors <= tolerance))
    indices = max(groups, key=len)
    if len(indices) < 2:
        return (None, [])
    if len(indices) <= len(proposals) / 2:
        return (None, [])
    selected = proposals[indices]
    centre = np.median(selected, axis=0).astype(np.float32)
    return (centre, selected.tolist())

def project(points, H):
    return cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), H).reshape(-1, 2)

def read_frame(cap, n):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n))
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f'Frame {n} unavailable')
    if abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - n - 1) > 0.5:
        raise RuntimeError('Unexpected decoded frame')
    return frame

def transfer_optical_flow(cap, start, end, anchors):
    reference = read_frame(cap, start)
    h, w = reference.shape[:2]
    gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    far_y = anchors[:2, 1].mean()
    near_y = anchors[2:, 1].mean()
    gap = near_y - far_y
    y0 = max(0, int(far_y + 0.04 * gap))
    y1 = min(int(0.85 * h), int(near_y + 0.18 * gap))
    left = max(0, int(anchors[3, 0] - 0.03 * w))
    right = min(w, int(anchors[2, 0] + 0.03 * w))
    mask[y0:y1, int(0.07 * w):left] = 255
    mask[y0:y1, right:int(0.93 * w)] = 255
    features = cv2.goodFeaturesToTrack(gray, maxCorners=1200, qualityLevel=0.005, minDistance=7, mask=mask, blockSize=7)
    if features is None or len(features) < 40:
        return (None, {})
    initial = features.copy()
    current = features.copy()
    previous = gray
    for n in range(start + 1, end + 1):
        frame = read_frame(cap, n)
        target = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        next_points, status, _ = cv2.calcOpticalFlowPyrLK(previous, target, current, None, winSize=(31, 31), maxLevel=3)
        if next_points is None:
            return (None, {})
        back, back_status, _ = cv2.calcOpticalFlowPyrLK(target, previous, next_points, None, winSize=(31, 31), maxLevel=3)
        if back is None:
            return (None, {})
        error = np.linalg.norm(current - back, axis=2).ravel()
        valid = (status.ravel() == 1) & (back_status.ravel() == 1) & (error <= 1.0) & np.isfinite(next_points.reshape(-1, 2)).all(axis=1)
        initial = initial[valid]
        current = next_points[valid]
        if len(current) < 30:
            return (None, {})
        previous = target
    a = initial.reshape(-1, 2)
    b = current.reshape(-1, 2)
    H, inliers = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
    if H is None or inliers is None:
        return (None, {})
    valid = inliers.ravel().astype(bool)
    if valid.sum() < 30:
        return (None, {})
    errors = np.linalg.norm(project(a[valid], H) - b[valid], axis=1)
    spread = np.ptp(a[valid], axis=0)
    evidence = {'inliers': int(valid.sum()), 'inlier_ratio': float(valid.mean()), 'median_error_px': float(np.median(errors))}
    if valid.mean() < 0.65 or np.median(errors) > 1.5 or spread[0] < 0.39 * w or (spread[1] < 0.2 * h):
        return (None, evidence)
    return (H, evidence)

def transfer_sift(cap, start, end, anchors):
    reference = read_frame(cap, start)
    target = read_frame(cap, end)
    a = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    h, w = a.shape
    mask_a = np.zeros_like(a)
    mask_b = np.zeros_like(b)
    far_y = anchors[:2, 1].mean()
    near_y = anchors[2:, 1].mean()
    gap = near_y - far_y
    y0 = max(int(0.18 * h), int(far_y - 0.25 * gap))
    y1 = min(int(0.85 * h), int(near_y + 0.18 * gap))
    left = max(0, int(anchors[3, 0] - 0.03 * w))
    right = min(w, int(anchors[2, 0] + 0.03 * w))
    mask_a[y0:y1, int(0.04 * w):left] = 255
    mask_a[y0:y1, right:int(0.96 * w)] = 255
    mask_b[int(0.18 * h):int(0.86 * h), :] = 255
    sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.008, edgeThreshold=12)
    k1, d1 = sift.detectAndCompute(a, mask_a)
    k2, d2 = sift.detectAndCompute(b, mask_b)
    evidence = {'method': 'SIFT reciprocal matching'}
    if d1 is None or d2 is None:
        return (None, evidence)
    if len(d1) < 2 or len(d2) < 2:
        return (None, evidence)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(d1, d2, k=2)
    backward = matcher.knnMatch(d2, d1, k=2)
    ratio = 0.7
    reciprocal = {}
    for pair in backward:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            reciprocal[m.queryIdx] = m.trainIdx
    good = []
    for pair in forward:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance and reciprocal.get(m.trainIdx) == m.queryIdx:
            good.append(m)
    evidence['matches'] = len(good)
    if len(good) < 40:
        return (None, evidence)
    x = np.float32([k1[m.queryIdx].pt for m in good])
    y = np.float32([k2[m.trainIdx].pt for m in good])
    tolerance = 2.0 * w / 1280
    cv2.setRNGSeed(42)
    H, inliers = cv2.findHomography(x, y, cv2.RANSAC, tolerance)
    if H is None or inliers is None:
        return (None, evidence)
    if not np.isfinite(H).all():
        return (None, evidence)
    valid = inliers.ravel().astype(bool)
    if valid.sum() < 30:
        return (None, evidence)
    error = np.linalg.norm(project(x[valid], H) - y[valid], axis=1)
    spread = np.ptp(x[valid], axis=0)
    centre = anchors[:, 0].mean()
    left_support = int((x[valid, 0] < centre).sum())
    right_support = int((x[valid, 0] >= centre).sum())
    evidence.update({'inliers': int(valid.sum()), 'inlier_ratio': float(valid.mean()), 'median_error_px': float(np.median(error)), 'horizontal_spread_px': float(spread[0]), 'vertical_spread_px': float(spread[1]), 'left_support': left_support, 'right_support': right_support})
    if valid.mean() < 0.65 or np.median(error) > 1.5 * w / 1280 or spread[0] < 0.39 * w or (spread[1] < 0.2 * h) or (min(left_support, right_support) < 10):
        evidence['reason'] = 'Alignment quality insufficient'
        return (None, evidence)
    rng = np.random.default_rng(42)
    order = rng.permutation(len(x))
    count = max(8, len(x) // 5)
    held_out = order[:count]
    training = order[count:]
    if len(training) < 30:
        return (None, evidence)
    H_test, _ = cv2.findHomography(x[training], y[training], cv2.RANSAC, tolerance)
    if H_test is None:
        return (None, evidence)
    held_error = np.linalg.norm(project(x[held_out], H_test) - y[held_out], axis=1)
    if not np.isfinite(held_error).all():
        return (None, evidence)
    evidence.update({'held_out_matches': len(held_out), 'held_out_median_error_px': float(np.median(held_error)), 'held_out_agreement': float(np.mean(held_error <= 3 * w / 1280))})
    if np.median(held_error) > 2 * w / 1280 or np.mean(held_error <= 3 * w / 1280) < 0.8:
        evidence['reason'] = 'Held-out alignment check failed'
        return (None, evidence)
    transferred = project(anchors, H)
    if not np.isfinite(transferred).all() or not cv2.isContourConvex(transferred.astype(np.float32)):
        return (None, evidence)
    evidence['status'] = 'Alignment accepted'
    return (H, evidence)

def transfer(cap, start, end, anchors):
    H, evidence = transfer_optical_flow(cap, start, end, anchors)
    if H is not None:
        evidence['method'] = 'Optical flow'
        return (H, evidence)
    print('Optical flow insufficient; evaluating SIFT fallback...')
    fallback_H, fallback_evidence = transfer_sift(cap, start, end, anchors)
    fallback_evidence['optical_flow_attempt'] = evidence
    return (fallback_H, fallback_evidence)

def camera_diagnostics(anchors, width, height):

    H = cv2.getPerspectiveTransform(
        WORLD, anchors
    )

    C = np.array([
        [1, 0, -width/2],
        [0, 1, -height/2],
        [0, 0, 1]
    ])

    a, b = (C @ H)[:, :2].T

    values = {}

    equations = {
        "orthogonal": (
            -np.dot(a[:2], b[:2]),
            a[2]*b[2]
        ),
        "equal_norm": (
            np.dot(b[:2], b[:2])
            - np.dot(a[:2], a[:2]),
            a[2]**2 - b[2]**2
        )
    }

    for name, (num, den) in equations.items():

        if abs(den) < 1e-12:

            values[name] = None
            continue

        f2 = float(num/den)

        values[name] = (
            float(np.sqrt(f2))
            if np.isfinite(f2) and f2 > 0
            else None
        )

    x = values["orthogonal"]
    y = values["equal_norm"]

    values["consistent_focal_assumptions"] = (
        x is not None
        and y is not None
        and abs(x-y)/max(x,y) <= 0.15
    )

    return values

def evaluate_reference(
    cap, reference_id, bounce, target_far
):

    target_id = int(bounce.frame_index)

    reference = read_frame(cap, reference_id)

    h, w = reference.shape[:2]

    record = {
        "reference_frame": reference_id,
        "accepted": False
    }

    proposals = []

    for threshold, saturation in SETTINGS:

        proposal = propose(
            reference, threshold, saturation
        )

        if proposal is not None:
            proposals.append(proposal)

    anchors, supporting = consensus(
        proposals, w
    )

    record["proposals"] = len(proposals)
    record["supporting_proposals"] = len(supporting)

    if anchors is None:

        record["reason"] = (
            "Unstable reference landmarks"
        )

        return record

    record["anchors"] = anchors.tolist()

    record["camera_diagnostics"] = (
        camera_diagnostics(anchors, w, h)
    )

    H, evidence = transfer(
        cap, reference_id, target_id, anchors
    )

    record["alignment"] = evidence

    if H is None:

        record["reason"] = (
            "Ground alignment insufficient"
        )

        return record

    transferred = project(anchors, H)

    if not (
        np.isfinite(transferred).all()
        and cv2.isContourConvex(transferred)
    ):

        record["reason"] = "Invalid geometry"
        return record

    errors = np.linalg.norm(
        transferred[:2] - target_far,
        axis=1
    )

    record["target_errors_px"] = errors.tolist()

    if np.max(errors) > 8*w/1280:

        record["reason"] = (
            "Target landmark mismatch"
        )

        return record

    metric = cv2.getPerspectiveTransform(
        transferred.astype(np.float32),
        WORLD
    )

    lateral, distance = project(
        [[bounce.x, bounce.y]],
        metric
    )[0]

    if not (
        np.isfinite([lateral, distance]).all()
        and -1.52 <= lateral <= 1.52
        and 0 <= distance <= 20.12
    ):

        record["reason"] = (
            "Outside expected pitch region"
        )

        return record

    estimates = []

    for proposal in supporting:

        q = project(proposal, H)

        if not (
            np.isfinite(q).all()
            and cv2.isContourConvex(q)
        ):
            continue

        matrix = cv2.getPerspectiveTransform(
            q.astype(np.float32), WORLD
        )

        value = project(
            [[bounce.x, bounce.y]],
            matrix
        )[0]

        if np.isfinite(value).all():

            estimates.append(value)

    if len(estimates) < 2:

        record["reason"] = (
            "Insufficient sensitivity evidence"
        )

        return record

    spread = np.ptp(
        np.asarray(estimates), axis=0
    )

    record["proposal_spread_m"] = (
        spread.tolist()
    )

    if spread[0] > 0.50 or spread[1] > 1.50:

        record["reason"] = (
            "Unstable metric coordinates"
        )

        return record

    record.update({
        "accepted": True,
        "lateral_m": float(lateral),
        "distance_m": float(distance),
        "reference_to_target": H.tolist(),
        "target_to_pitch": metric.tolist(),
        "transferred_landmarks": (
            transferred.tolist()
        )
    })

    return record

def sample_even(items, maximum=6):
    return items if len(items)<=maximum else [items[i] for i in np.linspace(0,len(items)-1,maximum).astype(int)]

def calibrate_event(root, dataset, info, event, output):
    eid=event["event"]
    result=dict(event_id=eid, projection_accepted=False, calibration_verified=False,
                ground_contact_verified=False, attempts=[])
    def withhold(reason):
        result["reason"]=reason
        return result
    if not eid or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in eid):
        return withhold("Invalid event identifier")
    bounce=event.get("bounce") or []
    if len(bounce)!=1:
        return withhold("Requires one unambiguous ranked candidate")
    b=bounce[0]
    frame=int(b["candidate_frame"])
    result["source_candidate_frame"]=frame
    if event.get("top_frame")!=frame:
        return withhold("Top candidate mismatch")
    if b.get("possible_near_repeat"):
        return withhold("Candidate marked as near-repeat; independent timing evidence needed")
    fps=float(info["fps"])
    start=round(float(event["start"])*fps)
    local=frame-start
    if not 0<=local<int(event["frames"]):
        return withhold("Candidate outside saved clip")
    folder=root/eid
    if event.get("asset")!=f"{dataset}/{eid}/":
        return withhold("Asset identity mismatch")
    clip=folder/"original.mp4"
    points=folder/"points.csv"
    if not clip.is_file() or not points.is_file():
        return withhold("Missing saved original clip or coordinates")
    with points.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    matches=[r for r in rows if int(r["frame"])==frame]
    if len(matches)!=1 or math.hypot(float(matches[0]["x"])-float(b["x"]),float(matches[0]["y"])-float(b["y"]))>2:
        return withhold("Candidate does not match a unique retained observation")
    cap=cv2.VideoCapture(str(clip))
    try:
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=int(event["frames"]) or abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.05:
            return withhold("Saved clip metadata mismatch")
        target=read_frame(cap,local)
        h,w=target.shape[:2]
        if (w,h)!=(int(info["width"]),int(info["height"])):
            return withhold("Saved clip dimensions mismatch")
        target_proposals=[]
        for threshold,saturation in SETTINGS:
            far,_=extract_pairs(target,threshold,saturation)
            if far:
                target_proposals.append(np.float32(far[0][1:]))
        target_far,supporting=consensus(target_proposals,w)
        if target_far is None:
            return withhold("Target landmark check unavailable")
        refs=sorted({int(r["frame"])-start for r in rows if start<=int(r["frame"])<frame})
        refs=sample_even(refs)
        if not refs:
            return withhold("No preceding retained observations")
        additional=[i for i in range(min(refs),local) if i not in refs]
        refs=sorted(set(refs+sample_even(additional)))
        result["reference_source_frames"]=[i+start for i in refs]
        candidate=SimpleNamespace(frame_index=local,x=float(b["x"]),y=float(b["y"]))
        for i in refs:
            print(f"  Reference source frame {i+start}",flush=True)
            try:
                r=evaluate_reference(cap,i,candidate,target_far)
            except (cv2.error,RuntimeError,np.linalg.LinAlgError,ValueError) as ex:
                r=dict(accepted=False,reason=str(ex))
            r["reference_source_frame"]=i+start
            result["attempts"].append(r)
        accepted=[r for r in result["attempts"] if r["accepted"]]
        # Stricter than teammate's single-reference conditional fallback.
        if len(accepted)<2:
            return withhold("Fewer than two acceptable references")
        estimates=np.array([[r["lateral_m"],r["distance_m"]] for r in accepted])
        spread=np.ptp(estimates,axis=0)
        result["reference_spread_m"]=spread.tolist()
        if spread[0]>.50 or spread[1]>1.50:
            return withhold("Reference projections disagree")
        lateral,distance=np.median(estimates,axis=0)
        result.update(projection_accepted=True,conditional_lateral_m=float(lateral),
                      conditional_distance_from_far_stumps_m=float(distance),
                      accepted_references=len(accepted),
                      status="Experimental geometry-only projection; contact and landmark identity unverified")
        best=min(accepted,key=lambda r:max(r["target_errors_px"]))
        overlay=target.copy()
        cv2.polylines(overlay,[np.rint(best["transferred_landmarks"]).astype(np.int32)],True,(255,255,0),2)
        cv2.drawMarker(overlay,(round(candidate.x),round(candidate.y)),(0,140,255),cv2.MARKER_DIAMOND,24,3)
        cv2.putText(overlay,"CONDITIONAL ONLY - VERIFY LANDMARKS",(20,35),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,255),2)
        cv2.imwrite(str(output/f"{eid}_calibration.jpg"),overlay)
        return result
    finally:
        cap.release()

def json_default(value):
    if isinstance(value,np.generic): return value.item()
    if isinstance(value,np.ndarray): return value.tolist()
    raise TypeError(type(value).__name__)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",default="match03")
    p.add_argument("--root",type=Path,default=Path.cwd())
    args=p.parse_args()
    dataset=args.dataset
    if not dataset or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in dataset):
        p.error("Invalid dataset ID")
    root=args.root/"data/results"/dataset
    summary=json.loads((root/"summary.json").read_text(encoding="utf-8-sig"))
    if summary.get("id")!=dataset: raise ValueError("Dataset identity mismatch")
    output=args.root/"data/auto_pitch_geometry_pilot"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(2)
    reports=[]
    for event in summary["events"]:
        print("Event:",event["event"],flush=True)
        try:
            r=calibrate_event(root,dataset,summary["video"],event,output)
        except (OSError,KeyError,ValueError,RuntimeError,cv2.error) as ex:
            r=dict(event_id=event.get("event"),projection_accepted=False,calibration_verified=False,ground_contact_verified=False,reason=str(ex))
        reports.append(r)
        print("  CONDITIONAL geometry estimate" if r["projection_accepted"] else "  WITHHELD: "+r.get("reason","Unknown"),flush=True)
    report=dict(dataset=dataset,source="CricketVisionAI v2.0-rc2 conditional_pitch_worker.py; local clip adapter",
                eligibility="Single ranked retained candidate; not equivalent to teammate's pitch-supported review gate; two agreeing references required",
                reports=reports,conditional_estimates=sum(r["projection_accepted"] for r in reports),
                verified_physical_positions=0,publication="Diagnostics only. Application and original results unchanged.")
    (output/"report.json").write_text(json.dumps(report,indent=2,default=json_default),encoding="utf-8")
    print("Conditional estimates:",report["conditional_estimates"],"/",len(reports))
    print("Verified physical positions: 0")
    print("Output:",output)

if __name__=="__main__":
    main()

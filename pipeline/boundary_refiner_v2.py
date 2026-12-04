
import math
import pandas as pd

from delivery_pipeline import (
    video_info,
    detect_local_cuts,
    refine_deliveries
)


def refine_deliveries_v2(
    video_path,
    complete_df,
    pre_padding=2.5,
    post_padding=2.0,
    sample_stride=2
):

    info = video_info(video_path)

    fps = info["fps"]
    duration = info["duration"]

    # Original refinement
    result = refine_deliveries(
        video_path,
        complete_df,
        pre_padding,
        post_padding,
        sample_stride
    ).copy()

    result["v1_start"] = result["refined_start"]
    result["v1_end"] = result["refined_end"]

    result["refinement_version"] = "ADBR V2"

    result["retry_used"] = False

    result["retry_status"] = "Original boundary retained"

    result["retry_cut"] = float("nan")

    # One sampling interval on either side
    tolerance = sample_stride / fps

    for idx, row in result.iterrows():

        if row["start_method"] != "Padding limit":
            continue

        result.loc[idx, "retry_used"] = True

        s = float(row["core_start"])
        e = float(row["core_end"])

        a = max(0, s - pre_padding)
        b = min(duration, e + post_padding)

        normal_cuts = detect_local_cuts(
            video_path, a, b,
            sample_stride=sample_stride
        )

        dense_cuts = detect_local_cuts(
            video_path, a, b,
            sample_stride=1
        )

        shifted_cuts = detect_local_cuts(
            video_path,
            a + 1/fps,
            b,
            sample_stride=sample_stride
        ) if a + 1/fps < b else []

        all_cuts = sorted(set(
            normal_cuts
            + dense_cuts
            + shifted_cuts
        ))

        # Search near the beginning of the bowling core
        nearby_cuts = [
            t for t in all_cuts
            if abs(t - s) <= tolerance + 1e-7
        ]

        if not nearby_cuts:

            result.loc[idx, "retry_status"] = (
                "No near-core cut - review padding"
            )

            continue

        before = [
            t for t in nearby_cuts
            if t <= s
        ]

        selected_cut = (
            max(before)
            if before
            else min(nearby_cuts)
        )

        # Never remove the original bowling core
        new_start = min(s, selected_cut)

        new_end = float(row["refined_end"])

        result.loc[idx, "refined_start"] = round(
            new_start, 3
        )

        result.loc[idx, "refined_duration"] = round(
            new_end - new_start, 3
        )

        result.loc[idx, "retry_cut"] = (
            selected_cut
        )

        result.loc[idx, "start_method"] = (
            "Near-core camera boundary"
        )

        result.loc[idx, "retry_status"] = (
            "Boundary recovered - visual review"
        )

    return result

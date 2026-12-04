
import math
import pandas as pd

from scoreboard_pipeline import resolve_score_format


def infer_format_consensus(
    records,
    window_seconds=30,
    min_window_support=5,
    min_window_agreement=0.80,
    min_global_agreement=0.85,
    min_supporting_windows=3,
    min_distinct_scores=3
):

    evidence = []

    for record in sorted(
        records,
        key=lambda r: r["timestamp"]
    ):

        if record.get("status") != "Provisional":
            continue

        resolved = resolve_score_format(
            record.get("raw_score")
        )

        fmt = resolved["format"]

        if fmt not in ("R-W", "W-R"):
            continue

        timestamp = float(record["timestamp"])

        evidence.append({
            "timestamp": timestamp,
            "raw_score": record["raw_score"],
            "runs": resolved["runs"],
            "wickets": resolved["wickets"],
            "format": fmt,
            "window": math.floor(
                timestamp / window_seconds
            )
        })

    evidence_df = pd.DataFrame(
        evidence,
        columns=[
            "timestamp",
            "raw_score",
            "runs",
            "wickets",
            "format",
            "window"
        ]
    )

    windows = []

    for window, group in evidence_df.groupby("window"):

        rw = int(
            (group["format"] == "R-W").sum()
        )

        wr = int(
            (group["format"] == "W-R").sum()
        )

        total = rw + wr

        agreement = max(rw, wr) / total

        if rw > wr:
            dominant = "R-W"

        elif wr > rw:
            dominant = "W-R"

        else:
            dominant = "Unknown"

        accepted = (
            total >= min_window_support
            and agreement >= min_window_agreement
            and dominant != "Unknown"
        )

        windows.append({
            "window": window,
            "start": window * window_seconds,
            "end": (window + 1) * window_seconds,
            "rw_support": rw,
            "wr_support": wr,
            "total_support": total,
            "agreement": agreement,
            "window_format": (
                dominant if accepted else "Unknown"
            )
        })

    window_df = pd.DataFrame(
        windows,
        columns=[
            "window",
            "start",
            "end",
            "rw_support",
            "wr_support",
            "total_support",
            "agreement",
            "window_format"
        ]
    )

    rw_total = int(
        (evidence_df["format"] == "R-W").sum()
    )

    wr_total = int(
        (evidence_df["format"] == "W-R").sum()
    )

    total = rw_total + wr_total

    dominant = (
        "R-W" if rw_total > wr_total
        else "W-R" if wr_total > rw_total
        else "Unknown"
    )

    agreement = (
        max(rw_total, wr_total) / total
        if total else 0.0
    )

    supporting_windows = int(
        (window_df["window_format"] == dominant).sum()
    ) if dominant != "Unknown" else 0

    conflicting_windows = int(
        (
            window_df["window_format"].isin(
                ["R-W", "W-R"]
            )
            & (window_df["window_format"] != dominant)
        ).sum()
    )

    dominant_evidence = evidence_df[
        evidence_df["format"] == dominant
    ]

    distinct_scores = len(
        dominant_evidence[
            ["runs", "wickets"]
        ].drop_duplicates()
    )

    checks = {
        "global_agreement":
            agreement >= min_global_agreement,

        "temporal_coverage":
            supporting_windows >= min_supporting_windows,

        "distinct_score_support":
            distinct_scores >= min_distinct_scores,

        "no_strong_conflicting_windows":
            conflicting_windows == 0
    }

    accepted = (
        dominant != "Unknown"
        and all(checks.values())
    )

    return {
        "inferred_format":
            dominant if accepted else None,

        "dominant_format": dominant,

        "rw_support": rw_total,
        "wr_support": wr_total,

        "global_agreement": agreement,

        "supporting_windows": supporting_windows,

        "conflicting_windows": conflicting_windows,

        "distinct_scores": distinct_scores,

        "status": (
            "Consensus accepted"
            if accepted else "Review required"
        ),

        "checks": checks,

        "evidence_df": evidence_df,

        "window_df": window_df
    }

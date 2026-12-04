"""Score-stage adapter from Match 03 notebook cells 403, 413, 415, 417, 418.
Does not load models or use any manual reference annotations.
For the two-innings benchmark, unresolved format or missing supported innings
boundary stops the stage, matching the original development preconditions.
"""
from collections import Counter
import pandas as pd
from scoreboard_pipeline import extract_match_label, build_score_events
from format_inference import infer_format_consensus
from innings_inference_v2 import infer_innings_boundaries
from reversal_detector import audit_score_anomalies


def analyse_score_records(records):
    records = sorted(records, key=lambda r: r["timestamp"])
    consensus = infer_format_consensus(records)
    fmt = consensus["inferred_format"]
    result = {"format_consensus": consensus, "automatic_format": fmt,
              "automatic_boundaries": [], "score_result": None}
    if fmt not in ("R-W", "W-R"):
        return {**result, "status": "Unresolved - score format"}
    innings = infer_innings_boundaries(records=records, score_format=fmt)
    boundaries = innings["proposed_boundaries"]
    result.update(innings_result=innings, automatic_boundaries=boundaries)
    if not boundaries:
        return {**result, "status": "Unresolved - no supported innings transition"}
    anomalies = audit_score_anomalies(stable_scores=innings["stable_scores"],
                                     records=records, boundaries=boundaries)
    counts = Counter()
    for record in records:
        label = extract_match_label(record.get("ocr_text", []))
        if label:
            counts[label] += 1
    prefixes = sorted({label.replace(" v ", "") for label, count in counts.items() if count >= 5})
    terminals = {}
    supported = (innings["candidates_df"].loc[lambda df: df["status"] == "Supported candidate"]
                 .sort_values("timestamp").reset_index(drop=True))
    for index, row in supported.iterrows():
        label = row["label_before"]
        if pd.notna(label) and label:
            terminals[index + 1] = label
    score_result = build_score_events(records=records, score_format=fmt,
                                      verified_boundaries=boundaries,
                                      verified_reversals=[],
                                      merged_prefixes=prefixes, terminal_labels=terminals)
    return {**result, "status": score_result["status"], "score_result": score_result,
            "automatic_prefixes": prefixes, "automatic_terminal_labels": terminals,
            "anomaly_audit": anomalies, "events_df": score_result["candidate_events_df"]}

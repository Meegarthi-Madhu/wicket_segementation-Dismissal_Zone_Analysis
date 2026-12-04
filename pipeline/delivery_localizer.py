
import pandas as pd
import numpy as np
import re


def parse_score(raw_score):

    match = re.fullmatch(
        r"(\d{1,3})\s*-\s*(\d{1,2})",
        str(raw_score).strip()
    )

    if not match:
        return None

    runs, wickets = map(int, match.groups())

    if not 0 <= wickets <= 10:
        return None

    return runs, wickets


def score_context(raw_score, event):

    score = parse_score(raw_score)
    before = parse_score(event["score_before"])
    after = parse_score(event["score_after"])

    if score is None:
        return "Missing"

    if before is None or after is None:
        return "Incompatible"

    runs, wickets = score

    old_runs, old_wickets = before
    new_runs, new_wickets = after

    if (
        wickets == old_wickets
        and old_runs <= runs <= new_runs
    ):
        return "Pre-wicket"

    if wickets >= new_wickets and runs >= old_runs:
        return "Post-wicket"

    if (
        wickets < old_wickets
        or (wickets == old_wickets and runs < old_runs)
    ):
        return "Earlier score"

    return "Incompatible"


def analyse_context(
    ocr_df,
    event,
    start,
    end,
    window_start,
    window_end,
    tolerance=0.6
):

    region = ocr_df[
        (ocr_df["timestamp"] >= start)
        & (ocr_df["timestamp"] < end)
    ].copy()

    nearby = ocr_df[
        (ocr_df["timestamp"] >= max(window_start, start-tolerance))
        & (ocr_df["timestamp"] < min(window_end, end+tolerance))
    ].copy()

    for df in [region, nearby]:

        df["context"] = df["raw_score"].apply(
            lambda score: score_context(score, event)
        )

    valid = region[region["status"] == "Provisional"]
    nearby_valid = nearby[nearby["status"] == "Provisional"]

    return {
        "pre_support": int(
            (valid["context"] == "Pre-wicket").sum()
        ),

        "post_support": int(
            (valid["context"] == "Post-wicket").sum()
        ),

        "earlier_support": int(
            (valid["context"] == "Earlier score").sum()
        ),

        "nearby_pre_support": int(
            (nearby_valid["context"] == "Pre-wicket").sum()
        ),

        "ambiguous_pre_support": int((
            (nearby["status"] == "Ambiguous")
            & (nearby["context"] == "Pre-wicket")
        ).sum()),

        "exact_pre_support": int(
            (valid["raw_score"] == event["score_before"]).sum()
        ),

        "observed_scores": list(dict.fromkeys(
            valid["raw_score"].dropna().tolist()
        ))
    }


def fuse_deliveries(
    ocr_df,
    events_df,
    clip_plan_df,
    intervals_df,
    tolerance=0.6
):

    associations = []
    selections = []

    events = events_df.sort_values(
        ["innings", "wickets_after"]
    )

    for _, event in events.iterrows():

        innings = int(event["innings"])
        wicket = int(event["wickets_after"])

        event_id = f"I{innings}_W{wicket:02d}"

        timestamp = float(event["refined_timestamp"])

        announcement = event.get("announcement_time")

        anchor = (
            min(timestamp, float(announcement))
            if pd.notna(announcement)
            else timestamp
        )

        base = {
            "event_id": event_id,
            "innings": innings,
            "wicket_number": wicket,
            "event_timestamp": timestamp,
            "score_before": event["score_before"],
            "score_after": event["score_after"]
        }

        plan = clip_plan_df[
            (clip_plan_df["innings"] == innings)
            & (clip_plan_df["wicket_number"] == wicket)
        ]

        event_candidates = []

        if not plan.empty:

            window_start = float(plan.iloc[0]["clip_start"])
            window_end = float(plan.iloc[0]["clip_end"])

            candidates = intervals_df[
                (intervals_df["start"] < window_end)
                & (intervals_df["end"] > window_start)
            ]

            for _, interval in candidates.iterrows():

                start = max(
                    float(interval["start"]), window_start
                )

                end = min(
                    float(interval["end"]), window_end
                )

                duration = end - start

                context = analyse_context(
                    ocr_df, event, start, end,
                    window_start, window_end, tolerance
                )

                pre = context["pre_support"]
                post = context["post_support"]

                if start > anchor + 0.4:
                    category, tier = "After wicket evidence", 0

                elif post > 0 and pre == 0:
                    category, tier = "Post-wicket score", 0

                elif post > 0 and pre > 0:
                    category, tier = "Mixed score - review", 1

                elif pre > 0:
                    category, tier = "Direct pre-wicket support", 3

                elif (
                    context["nearby_pre_support"] > 0
                    or context["ambiguous_pre_support"] > 0
                ):
                    category, tier = "Weak pre-wicket support", 2

                elif context["earlier_support"] > 0:
                    category, tier = "Earlier score - review", 1

                else:
                    category, tier = "Insufficient OCR context", 1

                if duration < 0.4 and tier >= 2:
                    category, tier = "Short view - review", 1

                lag = max(0.0, anchor - end)

                rank = (
                    10 * tier
                    + min(pre, 3) * 0.5
                    + min(context["exact_pre_support"], 2) * 0.5
                    + min(duration, 2.0) * 0.25
                    - min(lag, 40) * 0.04
                )

                record = {
                    **base,
                    "announcement_time": announcement,
                    "interval_id": int(interval["interval_id"]),
                    "delivery_start": round(start, 3),
                    "delivery_end": round(end, 3),
                    "duration": round(duration, 3),
                    "evidence_lag": round(lag, 3),
                    **context,
                    "context_category": category,
                    "context_tier": tier,
                    "rank_score": round(rank, 3)
                }

                associations.append(record)
                event_candidates.append(record)

        eligible = [
            row for row in event_candidates
            if row["context_tier"] >= 2
        ]

        if not eligible:

            selections.append({
                **base,
                "interval_id": np.nan,
                "delivery_start": np.nan,
                "delivery_end": np.nan,
                "selection_status": "Review required",
                "candidate_count": len(event_candidates)
            })

            continue

        best = max(
            eligible,
            key=lambda row: row["rank_score"]
        ).copy()

        best["selection_status"] = (
            "Supported candidate"
            if best["context_tier"] == 3
            else "Weak candidate - review"
        )

        best["candidate_count"] = len(event_candidates)

        selections.append(best)

    fusion_df = pd.DataFrame(associations)
    best_df = pd.DataFrame(selections)

    if not fusion_df.empty:

        fusion_df = fusion_df.sort_values(
            ["innings", "wicket_number", "rank_score"],
            ascending=[True, True, False]
        ).reset_index(drop=True)

    if not best_df.empty:

        duplicates = (
            best_df["interval_id"].notna()
            & best_df["interval_id"].duplicated(keep=False)
        )

        best_df.loc[
            duplicates, "selection_status"
        ] = "Shared interval - review"

    return fusion_df, best_df

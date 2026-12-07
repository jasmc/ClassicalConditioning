"""Recalculate the December Delay expression draft from authenticated event and sample grids."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from classical_conditioning.analysis.cs_us_windows import (
    counts_in_runs, evaluate_margin, finite_support, resolve_endpoint, resolve_pairs,
)


FRAME = "frame_activity_candidates-grid700.parquet"
STATE = "movement_state_candidates-grid700.parquet"
VIGOR = "legacy_distal_angular_speed_rad_per_ms"
MARGINS = (100, 0)


def replay_event_windows(row, trials, events, pulse_bounds, epoch, samples, exposure):
    """Keep raw arithmetic ratios and explicit shock-screened display outcomes."""
    ids, values = samples
    valid, moving = exposure
    support = finite_support(moving) if row["compact_only"] else None
    def finite_count(bounds):
        return counts_in_runs(support, bounds, epoch)
    pairs = resolve_pairs(row["fish"], row["condition"] == "Delay", row["protocol_sha256"],
                          len(events["CS"]), len(events["US"]))
    if pairs is None:
        raise ValueError(f"{row['fish']}: unresolved CS–US pairing map")
    records = []
    for trial in trials.itertuples(index=False):
        us = pairs.get(trial.trial)
        onset = events["US"][us][0] if us is not None else None
        if us is not None and onset is None:
            raise ValueError(f"{row['fish']} CS {trial.trial}: missing or invalid paired US onset")
        endpoint = resolve_endpoint(trial.cue_ms, events["CS"][trial.trial][1], 9000, onset)
        result = {"trial": trial.trial, "paired_us_ordinal": us,
                  "endpoint_relative_ms": endpoint - trial.cue_ms}
        for margin in MARGINS:
            windows, _, overlaps, lookup = evaluate_margin(
                ids, values, epoch, trial.cue_ms, endpoint, margin, pulse_bounds, us,
                finite_count=finite_count if support is not None else None,
            )
            valid_counts = [counts_in_runs(valid, bounds, epoch) for bounds in windows]
            moving_counts = [counts_in_runs(moving, bounds, epoch) for bounds in windows]
            finite_counts = [lookup["baseline_finite_samples"], lookup["response_finite_samples"]]
            if not all(n <= m <= v for n, m, v in zip(finite_counts, moving_counts, valid_counts, strict=True)):
                raise ValueError(f"{row['fish']} CS {trial.trial}: sample and exposure counts disagree")
            ratio = lookup["arithmetic_ratio"]
            log_difference = lookup["log_median_difference"]
            movement = (100 * (moving_counts[1] / valid_counts[1] - moving_counts[0] / valid_counts[0])
                        if all(valid_counts) else np.nan)
            suffix = f"_{margin}ms"
            for name, value in {
                "baseline_valid_nodes": valid_counts[0], "response_valid_nodes": valid_counts[1],
                "baseline_moving_nodes": moving_counts[0], "response_moving_nodes": moving_counts[1],
                "baseline_finite_vigor_nodes": finite_counts[0], "response_finite_vigor_nodes": finite_counts[1],
                "baseline_positive_vigor_nodes": lookup["baseline_positive_samples"],
                "response_positive_vigor_nodes": lookup["response_positive_samples"],
                "baseline_vigor_mean": lookup["baseline_mean"],
                "response_vigor_mean": lookup["response_mean"],
                "baseline_vigor_log_median": lookup["baseline_log_median"],
                "response_vigor_log_median": lookup["response_log_median"],
                "baseline_unrelated_us_ordinals": overlaps[0], "response_unrelated_us_ordinals": overlaps[1],
                "shock_overlap": any(overlaps),
                "arithmetic_ratio": ratio, "log_difference": log_difference, "movement_difference": movement,
            }.items():
                result[name + suffix] = value
        records.append(result)
    out = pd.DataFrame(records)
    out["paired_us_ordinal"] = out.paired_us_ordinal.astype("Int64")
    for margin in MARGINS:
        suffix = f"_{margin}ms"
        for value in ("arithmetic_ratio", "log_difference", "movement_difference"):
            out[value + "_screened" + suffix] = out[value + suffix].mask(out["shock_overlap" + suffix])
    return out

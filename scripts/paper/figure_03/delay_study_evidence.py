"""Build study passages directly from independently verifiable precision and timing tables."""
import json

import pandas as pd

from classical_conditioning.external_artifacts import relocated_external_directory


def md_table(headers, rows):
    def line(r):
        return "| " + " | ".join(str(x).replace("|", " / ") for x in r) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(r) for r in rows)])


def link(label, path):
    return f"[{label}](<{relocated_external_directory(path).resolve().as_uri()}>)"


def evidence_sections(run):
    training = run / json.loads((run / "manifest.json").read_text())["training"]
    windows = pd.read_csv(run / "precision-windows.csv")
    test = windows.loc[windows.phase.eq("Test 1-5") & windows.pair_observed]
    rescued = test.loc[test.pair_below_movement_floor, ["fish", "trial"]].drop_duplicates()
    precision = [f"**What the brief bouts supply.** In early Test, {len(rescued)} otherwise measurable trials had at least one window below the 10% moving-time floor. For each window, recompute its median log speed after deleting all samples belonging to one detector bout at a time. Take the largest absolute change and summarize those changes across windows. Deletion is undefined when a single bout supplies the entire estimate.",
        md_table(["Early-Test window","Windows","One bout only","Median largest change","90th percentile of largest change"],
            [[band,len(g),int(g.contributing_bouts.eq(1).sum()),f"{g.max_abs_delete_bout_change.median():.3f} ln",
              f"{g.max_abs_delete_bout_change.quantile(.9):.3f} ln"] for band,g in test.groupby("floor_band")]),
        "Some brief windows therefore supply genuine vigor observations. Others depend entirely on one bout. Keep the 10% floor explicit in the primary pilot and expose the underlying measurements. Bout deletion quantifies leverage within the observed window. It does not provide a confidence interval for that fish. " +
        link("Bout-level deletion results for Pre and Test",run/"precision-windows.csv")]
    late = pd.read_csv(training / "training-late-fish.csv").query("holdout == 'day'")
    fractions = pd.read_csv(run / "fractions.csv")
    lines = []
    for arm, part in late.groupby("condition"):
        row = fractions.loc[fractions.series.eq("All") & fractions.condition.eq(arm) &
                            fractions.rule.eq("Repeated Test + epoch_lme_late_only")].iloc[0]
        lines.append([arm,f"{part.training_flag.sum()}/{part.training_assessable.sum()}",
                      f"{row.flagged}/{row.assessable}"])
    late_section = ["The late-only epoch comparator fits the last ten scheduled training cues as an epoch and requires at least three usable trials in the last five. It ranks the terminal estimate against held-out terminal estimates.",
                    md_table(["Arm","Late-epoch training flag","Repeated Test plus late-epoch flag"],lines),
                    link("Late-only epoch decisions and reference sizes",training/"training-late-fish.csv")]
    comparisons = pd.read_csv(training/"training-control-contrasts.csv")
    worked = comparisons.query("fish == '20221115_01' and method == 'block' and holdout == 'day' and start_cs == 30").iloc[0]
    late_section.append(f"For example, paired fish **{worked.fish}** showed a Pre-to-training shift of {worked.own_change:+.3f} ln units at CS 30–34. The median shift in the {worked.calibration_block_n} observable matched controls from other days was {worked.reference_change:+.3f}. Its excess suppression was therefore {worked.own_minus_reference:+.3f} ln units. This local effect size describes how far the fish departed. The separate search rank accounts for the fact that ten training blocks could be inspected.")
    timing = pd.read_csv(training/"training-timing-summary.csv")
    target = timing.loc[timing.series.eq(2022) & timing.condition.eq("Delay")]
    keys = [("null_drift","flagged"),("sustained","flagged"),("late_only","flagged"),
            ("interrupted","interrupted_pattern"),("interrupted_gap","middle_unobservable")]
    timing_rows = []
    for method, g in target.groupby("method"):
        scores = g.set_index(["scenario","metric"]).mean_fraction
        timing_rows.append([method,*[f"{100*scores.loc[k]:.1f}%" for k in keys]])
    timing_section = ["""**Can the model identify an interruption?** A separate 1,024-replicate experiment planted 0.25 ln-unit effects in paired fish on actual observation schedules with serial noise and day drift. The interruption criterion requires support early, an observed attenuation in the middle and renewed later support. In this experiment a fully masked middle makes a sustained and an interrupted trajectory observationally identical.""",
        md_table(["Training model","Any flag under null","Any flag with sustained response","Any flag with late response",
                  "Complete interrupted pattern detected","Missing middle judged unresolved"],timing_rows),
        "The block search had the highest detection of the planted interrupted pattern among these fixed model choices. Even that detection rate was low. Treat timing and intermittent expression as unresolved for fish without direct local evidence. The larger number of paired fish flagged by the spline does not establish greater accuracy. Smoothness and covariance ratios were fixed for the comparison. " +
        link("All timing scenarios, denominators and Monte Carlo errors",training/"training-timing-summary.csv")]
    return {key:"\n\n".join(part) for key,part in
            [("PRECISION",precision),("LATE",late_section),("TIMING",timing_section)]}

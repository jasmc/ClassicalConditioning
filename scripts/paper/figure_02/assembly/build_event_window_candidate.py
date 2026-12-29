"""Refit and render Figure 2 G–I from event-window outcomes and the locked assembly."""
# Retired before project imports: this recipe fixes the superseded Figure 2 pool.
if __name__ == "__main__":
    raise SystemExit("Retired Figure 2 producer. Use scripts.paper.figure_02.population for both layouts.")

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from urllib.parse import quote
import platform
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from scripts.paper.figure_02.assembly.replay_event_windows import read_checked, PARENT_LOCK_SHA256
from scripts.reviews.figure2_evidence import CANONICAL
from scripts.paper.figure_02.population import require_roster, require_trials

ASSAYS = {"Delay": "delay", "3 s trace": "trace3", "10 s trace": "trace10"}
UNCHANGED_ASSAY_ARTIFACTS = ("heatmap-cells.csv", "fish-blocks.csv", "block-Holm18.csv",
                             "paired-block-changes.csv", "block-models.csv", "block-model-fit.json")
NS = "{http://www.w3.org/2000/svg}"
STATE = Path("docs/paper/figures/figure-02/current-state.json")
VERSION = "figure-02-event-windows-20261207-v1"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(parent, source, output):
    lock = read_checked(parent / "version-lock.json", PARENT_LOCK_SHA256, json.load)
    paths = lock["files_relative_to_package"]

    def old_file(name, read):
        return read_checked(parent / name, paths[name]["sha256"], read)

    def copy(name):
        destination = output / name
        destination.parent.mkdir(exist_ok=True, parents=True)
        old_file(name, lambda stream: destination.write_bytes(stream.read()))

    # Check before copying any historical pooled statistics into a new run.
    require_roster(old_file("roster.csv", pd.read_csv))
    windows = pd.read_parquet(source / "window-outcomes.parquet")
    for margin in (0, 100):
        require_trials(windows.loc[windows.figure2 & windows.margin_ms.eq(margin)], margin=margin)
    for name in ("statistics_engine.py", "fit_delay_gamm.py", "roster.csv"):
        copy(name)
    for folder in ASSAYS.values():
        for name in UNCHANGED_ASSAY_ARTIFACTS:
            copy(f"{folder}/{name}")

    primary = windows.loc[windows.margin_ms.eq(100) & windows.figure2]
    primary.to_parquet(output / "primary-fish-trials.parquet", index=False)
    renderer = old_file("render.py", lambda stream: stream.read().decode("utf-8-sig"))
    state = json.loads(STATE.read_bytes())
    if state["presentation_lock"]["sha256"] != PARENT_LOCK_SHA256:
        raise ValueError("Selected Figure 2 presentation changed")
    (output / "starting-state.json").write_text(json.dumps({
        "path": str(STATE.resolve()), "sha256": digest(STATE),
        "previous_presentation": state["presentation_lock"],
    }, indent=2), encoding="utf-8")
    measurements = old_file("measure_presentation.py", lambda stream: stream.read().decode("utf-8-sig"))
    measurements = measurements[:measurements.index('assert data["endpoints"]==')]+'''
report=json.loads((out/"verification.json").read_bytes())["assays"]
def phase_label(cs):
    if cs <= 14:
        return f"Pre {cs-4}"
    if cs <= 64:
        return f"Train {cs-14}"
    return f"Test {cs-64}"
expected={}
for name, letter in zip(("Delay", "3 s trace", "10 s trace"), "ghi", strict=True):
    marked=report[name]["marked_acquisition_trials"]
    contiguous=len(marked)>1 and all(b-a==1 for a,b in zip(marked, marked[1:]))
    labels=[phase_label(marked[0]), phase_label(marked[-1])] if contiguous else []
    expected[letter]=[label for label in labels if not label.startswith("Pre ")]
assert data["endpoints"] == expected, (data["endpoints"], expected)
assert all(abs(a-b)<.1 for a,b in zip(data["canvas_mm"][2:], [159,152], strict=True)),data["canvas_mm"]
print(data["keys"])
'''
    (output / "measure_presentation.py").write_text(measurements, encoding="utf-8")
    canonical_href = "file:///" + quote(CANONICAL.as_posix(), safe="/:")
    old_method = (
        "Vigor uses the [−15, 0) s baseline and the [0, 9), [0, 13), and [0, 20) s response windows for Delay, 3 s Trace and 10 s Trace, respectively. "
    )
    old_missing = "An empty positive-vigor window is undefined. Fixed response windows sometimes overlap logged US pulses. Intervals use only resamples with a defined estimate. "
    if renderer.count(old_method) != 1 or renderer.count(old_missing) != 1:
        raise ValueError("Locked renderer timing text differs")
    renderer = renderer.replace(old_method, (
        "From logged CS onset, the baseline is [−15, −0.10) s and response is [+0.10, E−0.10) s. "
        "E is the actual logged paired US onset, or 9, 13 or 20 s for a catch or unpaired trial in Delay, "
        "3 s Trace or 10 s Trace, respectively. Log vigor uses medians of eligible positive within-bout samples. "
    )).replace(old_missing, (
        "An empty positive-vigor window is undefined. Intervals use only resamples with a defined estimate. "
        "The supplement links the zero-margin comparison and the unrelated logged US overlap audit. "
    )).replace(
        "The fixed vigor windows can overlap logged US pulses. The outcome describes movement in the specified window and can include post-US movement.",
        "G–I use the 100 ms event-defined windows. Some windows overlap unrelated logged US pulses. "
        "The timing summary reports defined and common-defined trial counts. The trial ledger contains both margins, "
        "the log-vigor outcomes, arithmetic ratios, and overlapping unrelated US identifiers."
    ).replace(
        '<a href="roster.csv">Assay membership</a> · <a href="provenance/index.html">Fish-by-fish run evidence and dispositions</a> · ',
        '<a href="roster.csv">Assay membership</a> · <a href="window-summary.csv">Window summary</a> · '
        f'<a href="{canonical_href}/window-outcomes.parquet">Canonical trial ledger</a> · '
    ).replace(
        '<a href="provenance/index.html">Snapshot and receipt/product SHA-256 bindings</a> · ',
        f'<a href="{canonical_href}/window-inputs.json">Receipt and product SHA-256 bindings</a> · '
    )
    (output / "render.py").write_text(renderer, encoding="utf-8")


def fit(output, assay):
    require_roster(pd.read_csv(output / "roster.csv"))
    sys.path.insert(0, str(output))
    import statistics_engine as engine
    windows = pd.read_parquet(output / "primary-fish-trials.parquet", filters=[("assay", "==", assay)])
    require_trials(windows, assay)
    data = windows.rename(columns={
        "acquisition_cs": "trial_number", "baseline_log_median": "baseline_logmedian",
        "response_log_median": "response_logmedian",
    })
    data["condition_id"] = np.where(data.group.eq("Control"), "control", "delay")
    samples = {}
    for group in ("control", "delay"):
        samples[group] = data.loc[data.condition_id.eq(group)].pivot(index="fish_id", columns="trial_number",
            values="response_minus_baseline_log_median").sort_index().reindex(columns=engine.ORDINALS).to_numpy()
    dest = output / ASSAYS[assay]
    engine.observed(samples, dest)
    with engine.threadpool_limits(limits=1):
        engine.fit_trial(engine.review.prepare_input(data), samples, dest)
    print(f"{assay}: trial model completed", flush=True)


def verify(parent, output):
    def elements(path):
        root = ET.parse(path).getroot()
        return {entry.get("id"): entry for entry in root.iter() if entry.get("id")}

    def frame(group):
        patch = next(node for node in group if node.get("id", "").startswith("patch_"))
        return next(patch.iter(NS + "path")).get("d")

    old, new = (elements(path / "Figure-2.svg") for path in (parent, output))
    axes = ([f"heatmap-{i}-{j}" for i in range(3) for j in range(2)] +
            [f"block-plot-{i}" for i in "def"] +
            [f"trial-{row}-{i}" for i in "ghi" for row in ("observed", "fitted")])
    for key in axes:
        if frame(old[key]) != frame(new[key]):
            raise ValueError(f"{key}: locked axes frame moved")
    for letter in "abcdefghi":
        a, b = [next(doc["panel-" + letter].iter(NS + "text")) for doc in (old, new)]
        if (a.text, a.get("transform")) != (b.text, b.get("transform")):
            raise ValueError(f"Panel {letter}: letter moved")
    trials = pd.read_parquet(output / "primary-fish-trials.parquet").query("5 <= acquisition_cs <= 94")
    report = {}
    for assay, folder in ASSAYS.items():
        dest = output / folder
        for name in UNCHANGED_ASSAY_ARTIFACTS:
            if digest(dest / name) != digest(parent / folder / name):
                raise ValueError(f"{assay}: modified locked A–F tables")
        single = trials.loc[trials.assay.eq(assay)].copy()
        single["group"] = np.where(single.group.eq("Control"), "control", "delay")
        expected = single.groupby(["group", "acquisition_cs"]).response_minus_baseline_log_median.agg(["median", "count"])
        observed = pd.read_csv(dest / "observed-trajectory.csv").set_index(expected.index.names).sort_index()
        np.testing.assert_allclose(observed[["median", "contributing_fish"]], expected, rtol=0, atol=1e-12, equal_nan=True)
        groups = single.groupby(["group", "acquisition_cs"]).response_minus_baseline_log_median.mean().unstack(0)
        contrast = pd.read_csv(dest / "trial-contrasts.csv").set_index("acquisition_cs").sort_index()
        raw_gap = groups["control"] - groups["delay"]
        np.testing.assert_allclose(contrast.unsmoothed_gap_estimate, raw_gap, rtol=0, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(contrast.unsmoothed_change_estimate, raw_gap - raw_gap.loc[5:14].mean(),
                                   rtol=0, atol=1e-12, equal_nan=True)
        diag = json.loads((dest / "trial-fit.json").read_bytes())
        if int(expected["count"].sum()) != diag["fish_trials"]:
            raise ValueError(f"{assay}: model trial accounting mismatch")
        if diag["model_refits_succeeded"] < 950:
            raise ValueError(f"{assay}: insufficient model refits for simultaneous bands")
        report[assay] = {
            "defined_model_rows": diag["fish_trials"],
            "successful_refits": diag["model_refits_succeeded"],
            "marked_acquisition_trials": contrast.index[contrast.mixed_gap_marked].tolist(),
            "observed_and_raw_gap_independently_recomputed": True,
            "observed_values_outside_plot_range": int(observed["median"].abs().gt(.30).sum()),
            "observed_band_ends_outside_plot_range": int(observed[["lower", "upper"]].abs().gt(.30).sum().sum()),
            "fitted_gaps_outside_plot_range": int(contrast.mixed_gap_estimate.abs().gt(.30).sum()),
            "fitted_band_ends_outside_plot_range": int(contrast[["mixed_gap_lower", "mixed_gap_upper"]].abs().gt(.30).sum().sum()),
        }
    (output / "verification.json").write_text(json.dumps({
        "same_svg_axes_frames": axes, "same_svg_letter_positions": list("abcdefghi"), "assays": report,
    }, indent=2), encoding="utf-8")


def render(parent, output):
    require_roster(pd.read_csv(output / "roster.csv"))
    require_trials(pd.read_parquet(output / "primary-fish-trials.parquet"))
    subprocess.run([sys.executable, str(output / "fit_delay_gamm.py"),
                    str(output / "primary-fish-trials.parquet")], check=True)
    subprocess.run([sys.executable, str(output / "render.py")], check=True)
    verify(parent, output)


def finish(parent, numerical, output):
    require_roster(pd.read_csv(output / "roster.csv"))
    require_trials(pd.read_parquet(output / "primary-fish-trials.parquet"))
    # The shared ledger also powers other figures. Verify both Figure 2 margins
    # before admitting any summary from this legacy producer.
    ledger = pd.read_parquet(numerical / "window-outcomes.parquet")
    for margin in (0, 100):
        require_trials(ledger.loc[ledger.figure2 & ledger.margin_ms.eq(margin)], margin=margin)
    summary = pd.read_csv(numerical / "window-summary.csv").query('scope == "figure2"')
    summary.to_csv(output / "window-summary.csv", index=False)
    for name in ("build_event_window_candidate.py", "publish_event_window_candidate.py"):
        shutil.copyfile(Path(__file__).with_name(name), output / name)
    repo = Path.cwd()
    sources = [repo / name for name in ("uv.lock", "src/classical_conditioning/analysis/cs_us_windows.py",
               "src/classical_conditioning/analysis/inference/panel_g_review.py",
               "src/classical_conditioning/analysis/inference/panel_g_fast_lmm.py")]
    final = ledger.query("figure2 and margin_ms == 100")
    staged = pd.read_parquet(output / "primary-fish-trials.parquet")
    compare = ["assay", "fish_id", "group", "acquisition_cs"]
    fields = compare + ["cue_ms", "paired_us", "endpoint_ms_from_cue",
                        "baseline_log_median", "response_log_median", "response_minus_baseline_log_median"]
    pd.testing.assert_frame_equal(
        final[fields].sort_values(compare, ignore_index=True), staged[fields].sort_values(compare, ignore_index=True),
        check_dtype=False, atol=1e-12, rtol=0,
    )
    inputs = [CANONICAL / "window-outcomes.parquet", CANONICAL / "manifest.json", parent / "version-lock.json"]
    if digest(numerical / "window-outcomes.parquet") != digest(inputs[0]):
        raise ValueError("Canonical trial data digest differs")
    manifest = {
        "version": VERSION,
        "operation": "Event-window replay and G–I model refit. A–F display tables are inherited from the locked parent.",
        "primary_outcome": "response minus baseline median(log positive within-bout angular speed)",
        "ratio_status": "separate arithmetic response/baseline mean-vigor companion",
        "status": "provisional observational candidate",
        "repository_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "versions": {"python": platform.python_version(),
                     **{lib: version(lib) for lib in ("numpy", "pandas", "scipy", "statsmodels", "pyarrow", "matplotlib")}},
        "inputs_and_sources": {str(path): digest(path) for path in inputs + sources},
        "files": {p.relative_to(output).as_posix(): digest(p) for p in sorted(output.rglob("*"))
                  if p.is_file() and p.suffix != ".pyc"
                  and p.name not in ("manifest.json", "primary-fish-trials.parquet")},
    }
    from classical_conditioning.reviews.evidence_graph import check_graph, package_nodes, require_matches
    from scripts.reviews.figure2_evidence import ledger_sources
    ledger_sources(manifest)
    require_matches(check_graph(package_nodes(output, manifest)))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "fit", "render", "finish"))
    parser.add_argument("parent", type=Path)
    parser.add_argument("numerical", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assay", choices=ASSAYS)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    if args.step == "prepare":
        prepare(args.parent, args.numerical, args.output)
    elif args.step == "fit":
        if args.assay is None:
            parser.error("--assay is required for fit")
        fit(args.output, args.assay)
    elif args.step == "render":
        render(args.parent, args.output)
    else:
        finish(args.parent, args.numerical, args.output)

"""Rebuild Delay artwork inside the authenticated Figure 2 assembly."""
import base64
import hashlib
import io
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from PIL import Image

from classical_conditioning.external_artifacts import resolve_artifact
from classical_conditioning.figures.presentation_profiles import load_presentation_profile
from classical_conditioning.figures.review_html import svg_editing_page
from classical_conditioning.figures.theme import apply_theme
from delay_d_statistics import annotate, calculate, evidence_bytes

REPO = Path.cwd()
WORK = Path(__file__).resolve().parent
POOL = Path(r"F:\Digested Data\paper-behavioral-reanalysis\delay-pooled-observations-20261205-v1")
REPLAY = next(POOL.glob("numerical-verification-*/verified.jsonl"))
STATE = REPO / "docs/paper/figures/figure-02/current-state.json"
SVG = "http://www.w3.org/2000/svg"
XL = "{http://www.w3.org/1999/xlink}href"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", XL[1:].split("}")[0])


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Hash mismatch: {path}")
    return data


def matrix(table, condition):
    m = table[table.condition_id.eq(condition)].pivot(
        index="acquisition_trial", columns="bin_index", values="robust_z"
    )
    np.testing.assert_array_equal(m.index, range(5, 95))
    np.testing.assert_array_equal(m.columns, range(40))
    return m.to_numpy()


def path(points, close=False):
    parts = []
    start = True
    for x, y in points:
        if not np.isfinite(y):
            start = True
            continue
        parts.append(f"{'M' if start else 'L'} {x:.6f} {y:.6f}")
        start = False
    return " ".join(parts) + (" Z" if close and parts else "")


def path_coordinates(node):
    return np.array([float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", node[0].get("d"))]).reshape(-1, 2)


def blocks(inventory, manifest):
    rows = []
    for r in inventory.loc[inventory.current_rule_eligible].itertuples():
        file = Path(r.cs_results)
        raw = io.BytesIO(checked(file, manifest["inputs"][r.recording_id][str(file)]))
        t = pd.read_csv(raw) if file.suffix == ".csv" else pd.read_parquet(raw)
        t = t.rename(columns={"source_ordinal": "trial", "acquisition_cs": "trial"}).sort_values("trial")
        np.testing.assert_array_equal(t.trial, range(1, 95))
        contrast = t.response_log_median - t.baseline_log_median
        for label, lo, hi in (("PT", 10, 14), ("ET", 65, 69), ("LT", 90, 94)):
            values = contrast[t.trial.between(lo, hi) & np.isfinite(contrast)]
            value = float(values.median()) if len(values) >= 3 else np.nan
            rows.append((r.recording_id, r.assignments.split(" / ")[1], label, len(values), value))
    return pd.DataFrame(rows, columns=["fish", "condition", "block", "eligible_trials", "log_difference"])


def draw_blocks(ids, block_data, panel="D", owner="matched-D"):
    pairs = (("control", "#00aeef"), ("delay", "#ec008c") if panel == "D" else ("trace", "#f15a29"))
    letter = panel.lower()
    for condition, colour in pairs:
        label = condition.lower()
        prefix = f"{owner}__{panel}-{label}-"
        ax = ids[f"{owner}__axes__{letter}-{label}__main"]
        z = path_coordinates(ids[prefix + "zero"])[0, 1]
        box = path_coordinates(ids[prefix + "data-rectangle"])
        scale = np.ptp(box[:, 1]) / .5
        x = path_coordinates(ids[prefix + "median"])[:, 0]
        clip = ids[prefix + "zero"][0].get("clip-path")
        fish = block_data[block_data.condition.str.lower().eq(condition)].pivot(
            index="fish", columns="block", values="log_difference"
        )[["PT", "ET", "LT"]]
        for n in list(ax):
            if n.get("id", "").startswith(tuple(prefix + p for p in ("fish-", "points-", "within-", "zero-label-", "iqr-", "median"))):
                ax.remove(n)
        group = ET.SubElement(ax, f"{{{SVG}}}g", id=f"fig2-{letter}-observation-{label}", attrib={"clip-path": clip})
        for fish_id, values in fish.iterrows():
            y = z - scale * values.to_numpy()
            trace = ET.SubElement(group, f"{{{SVG}}}g", id=f"fig2-{letter}-{label}-{fish_id}", opacity=".3")
            ET.SubElement(trace, f"{{{SVG}}}path", d=path(zip(x, y)), fill="none", stroke=colour, attrib={"stroke-width": ".5"})
            for a, b in zip(x, y):
                if np.isfinite(b):
                    ET.SubElement(trace, f"{{{SVG}}}circle", cx=str(a), cy=str(b), r=".65", fill=colour)
        summary = fish.quantile([.25, .5, .75]).to_numpy()
        low, med, high = z - scale * summary
        ET.SubElement(group, f"{{{SVG}}}path", d=path(zip(x, med)), fill="none", stroke="black", opacity=".72")
        for a, b, c, e in zip(x, low, med, high):
            ET.SubElement(group, f"{{{SVG}}}path", d=path([(a,b),(a,e)]), stroke="black", opacity=".72")
            ET.SubElement(group, f"{{{SVG}}}circle", cx=str(a), cy=str(c), r="1", fill="black", opacity=".72")
    figure = ids[f"{owner}__figure"]
    for n in list(figure):
        if n.get("id", "").startswith(f"{owner}__{panel}-between-"):
            figure.remove(n)


def draw_trajectory(ids, trajectory):
    zero = path_coordinates(ids["fig2__g__native__zero"])[0, 1]
    bottom = path_coordinates(ids["fig2__g__native__spine-bottom"])[0, 1]
    scale = (bottom - zero) / .21
    for label in ("Control", "Delay"):
        prefix = f"fig2__g__native__{label.lower()}-"
        line = ids[prefix + "median"][0]
        band = ids[prefix + "ci"][0]
        x = path_coordinates(ids[prefix + "median"])[:, 0]
        t = trajectory.loc[trajectory.condition_id.eq(label)].sort_values("acquisition_trial")
        np.testing.assert_array_equal(t.acquisition_trial, range(5, 95))
        assert len(x) == 90
        y = zero - scale * t[["median_log_difference", "pointwise_low", "pointwise_high"]].to_numpy()
        line.set("d", path(zip(x, y[:,0])))
        valid = np.flatnonzero(np.isfinite(y[:,1:]).all(axis=1))
        runs = np.split(valid, np.flatnonzero(np.diff(valid) != 1) + 1)
        band.set("d", " ".join(path([*zip(x[r], y[r,1]), *zip(x[r][::-1], y[r,2][::-1])], close=True) for r in runs if len(r)))
    stats = ids["edit-G-axes__g-stats__main"]
    for n in list(stats):
        if re.search(r"__(D-|mean_p_|slope_p_|trial-)", n.get("id", "")):
            stats.remove(n)
    sample = ids["edit-G-node-63"]
    label = ET.SubElement(stats, f"{{{SVG}}}text", {
        "id": "fig2-g-observation-status", "x": "319.025197", "y": "83.528744",
        "style": sample.get("style", "") + ";text-anchor:middle",
    })
    label.text = "Descriptive"


def main():
    live = json.loads((POOL / "current.json").read_bytes())
    receipts = [json.loads(row) for row in REPLAY.read_text().splitlines() if row.strip()]
    receipt = next((r for r in reversed(receipts) if r["snapshot"] == live["snapshot"]), None)
    if receipt is None:
        receipt = json.loads(subprocess.check_output(
            [sys.executable, str(REPO / "scripts/workflows/metrics/verify_pooled_delay.py"), str(POOL)],
            text=True,
        ))
    snapshot = POOL / "snapshots" / receipt["snapshot"]
    manifest = json.loads(checked(snapshot / "manifest.json", receipt["manifest_sha256"]))
    assert receipt["passed"] == manifest["passed"]
    tab = {name: checked(snapshot / name, sha) for name, sha in manifest["numerical_files_sha256"].items()}
    inventory = pd.read_csv(io.BytesIO(tab["delay-inventory.csv"]))
    included = inventory.loc[inventory.current_rule_eligible]
    assert included.recording_id.is_unique and set(included.recording_id) == set(manifest["inputs"])
    assert included.assignments.value_counts().to_dict() == {
        f"Delay / {condition}": n for condition, n in manifest["passed"].items()
    }
    data = blocks(inventory, manifest)
    state_bytes = STATE.read_bytes()
    draft = json.loads(state_bytes)["draft"]
    def selected_bytes(key):
        binding = draft[key]
        selected = resolve_artifact(binding["path"], expected_sha256=binding["sha256"])
        return checked(selected, binding["sha256"])

    root = ET.fromstring(selected_bytes("working_svg"))
    legend = selected_bytes("legend").decode()
    ids = {x.get("id"): x for x in root.iter() if x.get("id")}
    protected = {k: digest(ET.tostring(ids[k])) for k in ("panel-E", "panel-F", "panel-H", "panel-I")}
    protected.update({k: digest(ET.tostring(n)) for k, n in ids.items() if k.startswith(("fig2__b", "fig2__c", "fig2__shared__colorbar"))})
    old_binding = draft["robust_heatmap_normalization"]["data"]
    old_file = resolve_artifact(old_binding["path"], expected_sha256=old_binding["sha256"])
    old = pd.read_parquet(old_file)
    current = pd.read_parquet(io.BytesIO(tab["pooled-heatmap.parquet"]))
    theme = apply_theme(profile=load_presentation_profile("nature-main"))
    cmap = mpl.colormaps[theme.single_fish_scaled_vigor_cmap].copy()
    cmap.set_bad("black")
    norm = mpl.colors.Normalize(-2, 2)
    for i, cond in enumerate(("Control", "Delay")):
        node = ids[f"fig2__a{i}__heatmap__vigor-cells"]
        old_image = np.asarray(Image.open(io.BytesIO(base64.b64decode(node.get(XL).split(",",1)[1]))).convert("RGBA"))
        cell = cmap(norm(np.ma.masked_invalid(matrix(old[old.panel.eq("A")], cond.lower())[::-1])), bytes=True)
        h, w = old_image.shape[:2]
        ys = ((np.arange(90) + .5) * h / 90).astype(int)
        xs = ((np.arange(40) + .5) * w / 40).astype(int)
        cols = np.all(old_image[ys,:,None,:] == cell[:,None,:,:], axis=3).sum(axis=0).argmax(axis=1)
        rows = np.all(old_image[:,xs,None,:] == cell.transpose(1,0,2)[None,:,:,:], axis=3).sum(axis=1).argmax(axis=1)
        np.testing.assert_array_equal(old_image, cell[rows[:,None], cols[None,:]])
        z = matrix(current, cond)
        new_cells = cmap(norm(np.ma.masked_invalid(z[::-1])), bytes=True)
        buf = io.BytesIO()
        Image.fromarray(new_cells[rows[:,None], cols[None,:]]).save(buf, format="PNG")
        node.set(XL, "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
    draw_blocks(ids, data)
    stats, changes = calculate(data)
    annotations = annotate(ids, stats, path_coordinates, SVG)
    draw_trajectory(ids, pd.read_csv(io.BytesIO(tab["pooled-trial-trajectory.csv"])))
    for k, old_sha in protected.items():
        assert digest(ET.tostring(ids[k])) == old_sha, k

    n = manifest["passed"]
    counts = data.groupby(["condition","block"]).log_difference.count().unstack()
    counts = {c: [int(counts.loc[c,b]) for b in ("PT","ET","LT")] for c in ("Control","Delay")}
    legend = legend.replace("Delay, 28/29", f"Delay, {n['Control']}/{n['Delay']}")
    legend = legend.replace("D values unchanged; E eligibility and D/E annotations corrected. ", "")
    legend = legend.replace(
        "Dagger: versus zero;",
        "Dagger: versus zero. Lines mark within-condition block changes and between-condition same-block contrasts. "
        "Between-condition comparisons of paired block changes are included in Holm18 and reported in the statistics table. Stars:",
    ).replace("Stars: stars:", "Stars:")
    legend = legend.replace("G row labels apply to H/I; H/I maximum three stars.", "The row labels apply to H and I. G is descriptive.")
    legend = legend.split("\nA–C now implement")[0].rstrip()
    legend += (
        f"\n\nA, D and G use the 5 December interim observational pool of {n['Delay']} Delay fish and "
        f"{n['Control']} controls after the current quality checks. Whole-fish adjudication is pending. "
        "Vigor uses the current 700 Hz movement and within-bout angular-speed pipeline. D contributors "
        f"at PT/ET/LT are {'/'.join(map(str,counts['Control']))} controls and {'/'.join(map(str,counts['Delay']))} Delay fish. "
        "The D plot retains the shared ±0.25 display range. G intervals omit resamples with no defined contributor. "
        "A heatmap colour represents vigor during detected bouts and uses equal fish weighting.\n"
    )
    root.set("aria-label", "Figure 2 with interim Delay and control results in A, D and G")
    evidence = {
        "scope": ["A", "D", "G"], "status": "provisional observational assembly",
        "snapshot": str(snapshot), "independent_replay": receipt,
        "numerical_inputs": manifest["numerical_files_sha256"],
        "starting_state_sha256": digest(state_bytes), "starting_svg": draft["working_svg"],
        "block_contributors": counts, "protected_elements_sha256": protected,
        "D_statistics": {
            "method": "two-sided exact sign and t-calibrated Brunner–Munzel tests with Holm correction across 18 comparisons",
            "producer": "scripts/paper/figure_02/trace10/trace10_panel_statistics.py:separate_tests",
            "producer_sha256": digest((REPO / "scripts/paper/figure_02/trace10/trace10_panel_statistics.py").read_bytes()),
            "test_implementation_sha256": digest((REPO / "src/classical_conditioning/analysis/bout_block_statistics.py").read_bytes()),
            "annotations": annotations,
        },
    }
    ET.SubElement(root, f"{{{SVG}}}metadata", id="delay-observational-remake").text = json.dumps(evidence)
    svg = ET.tostring(root, encoding="utf-8")
    assert STATE.read_bytes() == state_bytes
    out = WORK / f"figure-02-delay-D-statistics-{snapshot.name[:12]}"
    out.mkdir(exist_ok=False)
    files = {"figure.svg": svg, "legend.md": legend.encode(), "starting-state.json": state_bytes,
             "renderer-source.py": Path(__file__).read_bytes(),
             "figure.html": svg_editing_page(svg, scope_label="Figure 2", legend=legend).encode(),
             "block-values.csv": data.to_csv(index=False).encode(),
             "D-statistics-Holm18.csv": stats.to_csv(index=False).encode(),
             "D-paired-changes.csv": changes.to_csv(index=False).encode(),
             "D-annotations.json": evidence_bytes(annotations),
             "delay_d_statistics.py": Path(__file__).with_name("delay_d_statistics.py").read_bytes()}
    evidence["files_sha256"] = {name: digest(raw) for name, raw in files.items()}
    files["evidence.json"] = json.dumps(evidence, indent=2).encode()
    for name, raw in files.items():
        (out / name).write_bytes(raw)
    print(out)
    print(receipt)
    print(counts)
    print(stats.loc[stats.p_holm18.lt(.05), ["family", "condition", "left", "right", "p_holm18", "stars"]].to_string(index=False))


if __name__ == "__main__":
    main()

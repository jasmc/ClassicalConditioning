"""Rebuild the two Trace columns in the verified Delay-update assembly."""
import base64
import io
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from PIL import Image

from classical_conditioning.analysis.bout_block_statistics import VALUE
from classical_conditioning.external_artifacts import resolve_artifact
from classical_conditioning.figures.presentation_profiles import load_presentation_profile
from classical_conditioning.figures.review_html import svg_editing_page
from classical_conditioning.figures.theme import apply_theme
from delay_d_statistics import annotate
from remake_delay import SVG, XL, checked, digest, draw_blocks, matrix, path, path_coordinates

NS = "{" + SVG + "}"
HOME = Path(__file__).resolve().parent
REPO = Path.cwd()
PARENT = "figure-02-delay-D-statistics-20261205-81029c7f57a8"
PANE = {"BEH": ("matched-E", "matched-H"), "CFI": ("trace10-F", "trace10-I")}


def heatmaps(ids, letter, old, updated, cmap):
    to_rgba = lambda m: cmap(mpl.colors.Normalize(-2, 2)(np.ma.masked_invalid(m)), bytes=True)
    for i, cond in enumerate(("control", "trace")):
        image = ids[f"fig2__{letter.lower()}{i}__heatmap__vigor-cells"]
        old_image = np.asarray(Image.open(io.BytesIO(base64.b64decode(image.get(XL).split(",", 1)[1]))).convert("RGBA"))
        original = matrix(old[old.panel.eq(letter)], cond)
        new = matrix(updated, cond)
        if letter == "B":
            h, w = old_image.shape[:2]
            yc = ((np.arange(90) + .5) * h / 90).astype(int)
            xc = ((np.arange(40) + .5) * w / 40).astype(int)
            old_rgba = to_rgba(original[::-1])
            cols = np.all(old_image[yc,:,None,:] == old_rgba[:,None,:,:], axis=3).sum(0).argmax(1)
            rows = np.all(old_image[:,xc,None,:] == old_rgba.transpose(1,0,2)[None,:,:,:], axis=3).sum(1).argmax(1)
            np.testing.assert_array_equal(old_image, old_rgba[rows[:,None], cols[None,:]])
            pixels = to_rgba(new[::-1])[rows[:,None], cols[None,:]]
        else:
            np.testing.assert_array_equal(old_image, to_rgba(original))
            pixels = to_rgba(new)
        buf = io.BytesIO()
        Image.fromarray(pixels).save(buf, format="PNG")
        image.set(XL, "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
        image.set("data-robust-z-matrix-sha256", digest(np.asarray(new, dtype="<f8").tobytes()))
        image.attrib.pop("data-pooled-values-sha256", None)


def trajectories(ids, prefix, data):
    zero = path_coordinates(ids[prefix + "zero"])[0, 1]
    box = path_coordinates(ids[prefix + "observed-data-rectangle"])
    xlo, xhi = min(box[:, 0]), max(box[:, 0])
    scale = np.ptp(box[:, 1]) / .37
    traces = data.sort_values("acquisition_trial")
    for cond in ("control", "trace"):
        t = traces[traces.condition_id.eq(cond)]
        np.testing.assert_array_equal(t.acquisition_trial, range(5, 95))
        x = xlo + (xhi - xlo) * (t.acquisition_trial.to_numpy() - 4) / 91
        y = zero - scale * t[["median_log_difference", "pointwise_low", "pointwise_high"]].to_numpy()
        line = ids[prefix + cond + "-median"][0]
        line.set("d", path(zip(x, y[:, 0])))
        ci = ids[prefix + cond + "-CI"]
        fill = next(ci.iter(NS + "use")).get("style")
        clip = line.get("clip-path")
        for node in list(ci):
            ci.remove(node)
        valid = np.flatnonzero(np.isfinite(y[:, 1:]).all(axis=1))
        for span in np.split(valid, np.flatnonzero(np.diff(valid) != 1) + 1):
            if len(span):
                points = [*zip(x[span], y[span, 1]), *zip(x[span][::-1], y[span, 2][::-1])]
                ET.SubElement(ci, NS + "path", d=path(points, close=True), style=fill, attrib={"clip-path": clip})
    return lambda trial: xlo + (xhi - xlo) * (trial - 4) / 91


def marks(ids, panel, owner, folder, x):
    prefix = f"{owner}__{panel}-"
    group = ids[f"{owner}__axes__{panel.lower()}-statistics__main"]
    for child in list(group):
        id_ = child.get("id", "")
        if id_.startswith(prefix) and not id_.startswith(prefix + "phase-header-"):
            group.remove(child)
    style = next(ids[prefix + "phase-header-Pre"].iter(NS + "text")).get("style")
    completion = json.loads((folder / "completion.json").read_bytes())
    available = {Path(r["path"]).name: r["sha256"] for r in completion["outputs"]}
    mapping = {}
    spec = [
        ("D-interaction-tests.csv", "p_holm", "D", 30.298371),
        ("MR-local-block-tests.csv", "mean_p_fdr", "M", 38.802594),
        ("MR-local-block-tests.csv", "slope_p_raw", "R", 47.306817),
        ("MR-local-block-tests.csv", "slope_p_fdr", "R-FDR", 55.811040),
    ]
    for filename, field, role, y in spec:
        if filename not in available:
            label = ET.SubElement(group, NS + "text", x=str(x(49.5)), y=str(y), style=style)
            label.text = "n/a"
            continue
        tab = pd.read_csv(io.BytesIO(checked(folder / filename, available[filename])))
        for r in tab.itertuples():
            p = getattr(r, field)
            label = "n/a" if not np.isfinite(p) else "*" * sum(p < threshold for threshold in (.05, .01, .001))
            if label:
                id_ = f"fig2-{panel.lower()}-{role}-{r.block_10_name.replace(' ', '-')}"
                node = ET.SubElement(group, NS + "text", id=id_, x=str(x(r.center)), y=str(y), style=style)
                node.text = label
                mapping[id_] = {"source": filename, "field": field, "block": r.block_10_name,
                                "p": float(p) if np.isfinite(p) else None}
    if "phase-contrasts.csv" in available:
        tab = pd.read_csv(io.BytesIO(checked(folder / "phase-contrasts.csv", available["phase-contrasts.csv"])))
        for r in tab[tab.change_p_fdr.lt(.05)].itertuples():
            key = f"fig2-{panel.lower()}-T-FDR-{r.trial_number}"
            node = ET.SubElement(group, NS + "text", id=key, x=str(x(r.trial_number)), y="64.45",
                                 style="font: 4px Arial,sans-serif; text-anchor:middle")
            node.text = "★"
            mapping[key] = {"source": "phase-contrasts.csv", "field": "change_p_fdr",
                            "trial": r.trial_number, "p": r.change_p_fdr}
    else:
        ET.SubElement(group, NS + "text", x=str(x(49.5)), y="64.45", style=style).text = "n/a"
    return mapping


def main(folder):
    source = resolve_artifact(f"/Volumes/JOAQUIM/ClassicalConditioning Outputs/figures/figure-02/assembly/versions/{PARENT}/figure.svg")
    prior = json.loads((source.parent / "evidence.json").read_bytes())
    root = ET.fromstring(checked(source, prior["files_sha256"]["figure.svg"]))
    legend = checked(source.with_name("legend.md"), prior["files_sha256"]["legend.md"]).decode()
    ids = {x.get("id"): x for x in root.iter() if x.get("id")}
    protected = {k: digest(ET.tostring(ids[k])) for k in ("panel-D", "panel-G")}
    protected.update({k: digest(ET.tostring(n)) for k, n in ids.items() if k.startswith(
        ("fig2__a0__", "fig2__a1__", "fig2__shared__colorbar"))})
    earlier = json.loads(checked(source.with_name("starting-state.json"), prior["files_sha256"]["starting-state.json"]))
    binding = earlier["draft"]["robust_heatmap_normalization"]["data"]
    old = pd.read_parquet(resolve_artifact(binding["path"], expected_sha256=binding["sha256"]))
    theme = apply_theme(profile=load_presentation_profile("nature-main"))
    cmap = mpl.colormaps[theme.single_fish_scaled_vigor_cmap].copy()
    cmap.set_bad("black")
    snapshot = json.loads((folder / "inputs.json").read_bytes())
    mappings = {}
    block_counts = {}
    for scope, (block_owner, curve_owner) in PANE.items():
        heat, block, curve = scope
        files = snapshot["columns"][scope]["files"]
        sub = folder / scope
        heatmaps(ids, heat, old, pd.read_parquet(io.BytesIO(checked(sub / "pooled.parquet", files["pooled.parquet"]))), cmap)
        table = pd.read_csv(io.BytesIO(checked(sub / "blocks.csv", files["blocks.csv"])))
        block_counts[block] = {c: [int(((table.condition_id.eq(c)) & table["Selected block"].eq(k) & table.Eligible).sum())
                                   for k in ("PT", "ET", "LT")] for c in ("control", "trace")}
        table[VALUE] = table[VALUE].where(table.Eligible)
        data = table.rename(columns={"fish_id":"fish", "condition_id":"condition", "Selected block":"block", VALUE:"log_difference"})
        draw_blocks(ids, data, block, block_owner)
        stats = pd.read_csv(io.BytesIO(checked(sub / "holm18.csv", files["holm18.csv"])))
        mappings[block] = annotate(ids, stats, path_coordinates, SVG, block, block_owner)
        plot = pd.read_csv(io.BytesIO(checked(sub / "trajectory.csv", files["trajectory.csv"])))
        xpos = trajectories(ids, f"{curve_owner}__{curve}-", plot)
        mappings[curve] = marks(ids, curve, curve_owner, sub, xpos)
        print(scope, "marked tests", len(mappings[block]), "model marks", len(mappings[curve]), flush=True)
    for k, sha in protected.items():
        assert digest(ET.tostring(ids[k])) == sha, k

    counts3 = snapshot["columns"]["BEH"]["counts"]
    counts10 = snapshot["columns"]["CFI"]["counts"]
    legend = legend.replace("3sTrace, 90/89; 10sTrace, 32/29",
                            f"3sTrace, {counts3['control']}/{counts3['trace']}; 10sTrace, {counts10['control']}/{counts10['trace']}")
    a = legend.index("C/F/I share")
    b = legend.index("\n\n", a)
    legend = legend[:a] + (
        f"B, E and H use the current 3sTrace observational cohort. C, F and I use the current 10sTrace cohort. "
        f"The {len(snapshot['shared_controls'])} 10sTrace controls also contribute to 3sTrace. Their CS windows remain assay-specific. "
        "Fish inclusion review is pending. H and I use freshly fitted exploratory models and pointwise bootstrap intervals. "
        "The intervals omit resamples with no defined contributor."
    ) + legend[b:]
    legend = legend.replace("reported in the statistics table", "reported in the assay statistics tables")
    root.set("aria-label", "Figure 2 with updated Delay, 3sTrace and 10sTrace results")
    evidence = {"snapshot": snapshot["catalog"], "catalog_sha256": snapshot["catalog_sha256"],
                "source": str(source), "source_sha256": prior["files_sha256"]["figure.svg"],
                "retained_panels": ["A", "D", "G"], "protected_elements": protected,
                "block_contributors": block_counts, "annotations": mappings}
    ET.SubElement(root, NS + "metadata", id="trace-observational-remake").text = json.dumps(evidence)
    svg = ET.tostring(root, encoding="utf-8")
    output = HOME / ("figure-02-trace-reanalysis-" + snapshot["catalog_sha256"][:12])
    output.mkdir(exist_ok=False)
    (output / "figure.svg").write_bytes(svg)
    (output / "figure.html").write_text(svg_editing_page(svg, scope_label="Figure 2", legend=legend), encoding="utf-8")
    (output / "legend.md").write_text(legend, encoding="utf-8")
    for name in ("remake_trace.py", "trace_snapshot.py", "remake_delay.py", "delay_d_statistics.py"):
        (output / name).write_bytes((HOME / name).read_bytes())
    for f in folder.rglob("*"):
        if f.is_file():
            dest = output / f.relative_to(folder)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(f.read_bytes())
    evidence["files_sha256"] = {p.relative_to(output).as_posix():digest(p.read_bytes()) for p in output.rglob("*") if p.is_file()}
    (output / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())

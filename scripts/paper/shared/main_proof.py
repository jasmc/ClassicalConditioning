"""Reproduce the 29 December primary manuscript displays from checked saved analyses.

Run from Analysis with -m scripts.paper.shared.main_proof. Default is read-only.
--save writes a new cross-figure review. It does not publish to the gallery.
"""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timezone
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from classical_conditioning.figures.presentation_profiles import load_presentation_profile
from scripts.paper.figure_02 import population
from scripts.paper.shared.frozen_style import inspect_style

ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT.parent
WORK = HOME / "Paper Figures/Workspace"
ONE = WORK / "Figures/figure-01/assembly/studies/main-pipeline-20261227-v01"
OUT = WORK / "Shared Studies/cross-figure-reviews/main-proof-20261229-v01"
PROOF = "09913f02593ca12de6e495de0ed63ae38204802e23f113965061f22d752c75fe"
DISPLAY = "0062f789887af59c34ed9436e5f0a2b4d2c5ec816490f4cfe41f462db9b32d59"
NODE = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node"
RENDER = Path(__file__).with_suffix(".cjs")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def local(path):
    require(HOME in path.parents and path.resolve() == path, f"Unexpected path {path}")
    return path


def checked(path, expected, inputs):
    raw = local(path).read_bytes()
    actual = digest(raw)
    require(expected is None or actual == expected, f"Review changed input {path}")
    inputs[str(path)] = actual
    return raw


def frozen(inputs):
    for number in ("01", "02"):
        src = ROOT / f"docs/paper/figures/figure-{number}/current-state.json"
        state = json.loads(checked(src, None, inputs))
        for role in ("working_svg", "legend", "freeze_manifest"):
            item = state["frozen_display"][role]
            old = Path(item["path"])
            path = WORK / f"Figures/figure-{number}/frozen" / old.parent.name / old.name
            checked(path, item["sha256"], inputs)


def signed(svg, grid):
    """Keep x, segment breaks, ticks and all linked heatmap rows. Remap only E's y."""
    doc = ET.fromstring(svg)
    text = svg.decode()
    for index, trial in enumerate((10, 17, 63, 66, 93)):
        name = f"edit-E-trial-{trial}"
        trace = doc.find(f".//*[@id='{name}-trace']")
        clip = doc.find(f".//*[@id='{name}-clip']/{{*}}rect")
        require(trace.get("data-fish") == "20230419_10", "Changed example")
        bottom = float(clip.get("y")) + float(clip.get("height"))
        require(bottom == 90 + index * 85 and clip.get("height") == "60", "Changed axes")
        rows = grid[grid.acquisition_trial.eq(trial) & grid.scaled_vigor.notna()]
        path = trace.get("d")
        vertices = re.findall(r"([ML])([.0-9-]+),([.0-9-]+)", path)
        require(len(vertices) == len(rows) and path.count("M") + path.count("L") == len(rows),
                "Changed path topology")
        x, y = np.array([pair[1:] for pair in vertices], dtype=float).T
        np.testing.assert_allclose(x, 260 + (20 + rows.cs_relative_s) * 11.25, atol=6e-9, rtol=0)
        np.testing.assert_allclose(y, bottom - rows.scaled_vigor * 12, atol=6e-9, rtol=0)
        new_y = bottom - (rows.scaled_vigor + 1) * 60 / 7
        require(new_y.between(bottom - 60, bottom).all(), "Clipped signed intensity")
        revised = " ".join(f"{cmd}{xx},{yy:.8f}" for (cmd, xx, _), yy in zip(vertices, new_y))
        require(text.count(path) == 1, "Ambiguous path")
        text = text.replace(path, revised)
        # Preserve the frozen tick spacing. The midpoint is 2.5 on both scales.
        for idx, old, new in [(0, "0", "−1"), (2, "5", "6")]:
            pattern = rf'(<text [^>]*id="{name}__ytick_{idx}-label"[^>]*>){old}</text>'
            text, hits = re.subn(pattern, rf"\g<1>{new}</text>", text)
            require(hits == 1, "Missing tick")
        zero = bottom - 60 / 7
        line = (f'<line id="{name}-zero" x1="260" x2="710" y1="{zero}" y2="{zero}" '
                f'transform="{trace.get("transform")}" stroke="#777" stroke-width="0.5" '
                'stroke-dasharray="2 2" vector-effect="non-scaling-stroke"/>')
        anchor = text.rindex("<path", 0, text.index(revised))
        text = text[:anchor] + line + text[anchor:]
    result = ET.fromstring(text)
    for before, after in zip(doc, result, strict=True):
        if before.get("id") != "panel-E":
            require(ET.tostring(before) == ET.tostring(after), "Unexpected change outside E")
    return text.encode()


def key(svg):
    size = load_presentation_profile("nature-main").contract["styles"]["legend"]["font_size_pt"]
    legend = (f'<g id="trial-gap-key" font-family="Arial" font-size="{size}" fill="#000">'
              '<path d="M 141 457 v 3 M 143 457 v 3 M 145 457 v 3" stroke="#000000" stroke-width=".7"/>'
              '<text x="149" y="461">Marks show where the 95% band for the group gap excludes zero.</text></g>')
    position = svg.rindex(b"</svg>")
    return svg[:position] + legend.encode() + svg[position:]


def source():
    inputs = {}
    frozen(inputs)
    meta = json.loads(checked(ONE / "manifest.json", PROOF, inputs))
    file = Path(meta["artwork"])
    require(file == next(Path(k) for k in inputs if k.endswith(".svg")), "Different base figure")
    first = checked(file, meta["inputs"][str(file)], inputs)
    grid_file, = [Path(k) for k in meta["inputs"] if k.endswith("grid-traces.parquet")]
    grid = pd.read_parquet(io.BytesIO(checked(grid_file, meta["inputs"][str(grid_file)], inputs)))
    first_legend = checked(ONE / "legend.md", meta["files"]["legend.md"], inputs).decode()
    require(population.DISPLAY_SHA == DISPLAY, "Review the new population display")
    checked(population.DISPLAY / "manifest.json", DISPLAY, inputs)
    checked(population.RUN / "manifest.json", population.MANIFEST_SHA, inputs)
    checked(population.ART / "manifest.json", population.ART_SHA, inputs)
    roster, trials, bins = population.inputs()
    population.require_roster(roster)
    for margin in [100, 0]:
        population.require_trials(trials[trials.margin_ms.eq(margin)], margin=margin)
    require(roster.fish_id.nunique() == 254 and len(roster) == 279 and len(bins) == 914400,
            "Changed roster or heatmap coverage")
    for layout, ext in [("main", "svg"), ("main", "legend.md"), ("contrasts", "svg")]:
        raw = population.artwork(layout, ext)
        population.require_artwork(raw, layout, ext)
    for module in (Path(__file__).resolve(), RENDER, Path(population.__file__).resolve()):
        checked(module, None, inputs)
    return (signed(first, grid), key(population.artwork("main")), population.artwork("contrasts"),
            first_legend, population.artwork("main", "legend.md").decode(), inputs)


def render(docs):
    for data in docs.values():
        root = ET.fromstring(data)
        ids = {el.get("id") for el in root.iter() if el.get("id")}
        for el in root.iter():
            require(not el.tag.endswith("}script"), "Unexpected active content")
            for key, value in el.attrib.items():
                if key.endswith("href"):
                    require(value.startswith("data:") or value.removeprefix("#") in ids,
                            "Missing resource or external asset")
    drawings = {k: base64.b64encode(v).decode() for k, v in docs.items()}
    run = subprocess.run([NODE / "bin/node.exe", RENDER, NODE / "node_modules"],
                         input=json.dumps(drawings).encode(), cwd=ROOT, check=True,
                         stdout=subprocess.PIPE)
    record = json.loads(run.stdout)
    return {k: base64.b64decode(v) for k, v in record.pop("files").items()}, record


def legends(one, two):
    a = one.replace("\r", "").splitlines()
    a[2] = ("[Signed main display](figure-01.svg) · [PNG](figure-01.png) · "
            "[Display record](manifest.json) · [Original analysis and checks]"
            "(../../../Figures/figure-01/assembly/studies/main-pipeline-20261227-v01/manifest.json)")
    for i, line in enumerate(a):
        if line.startswith("**e**"):
            a[i] = line.split("Of 42,273")[0] + (
                "The signed axis spans −1 to 6 and includes all 42,273 defined samples. "
                "The dashed horizontal line marks the trial baseline median. "
                "Negative values indicate movement slower than that median. Blank intervals alone "
                "cannot establish immobility. The strips reproduce the matching rows of **h**. "
                "S11 retains the earlier 0–5 scale.")
    first = "\n".join(a) + "\n"
    base = "../../../../../Processed Data/paper-behavioral-reanalysis/" + population.VERSION
    counts = " · ".join(f"[{label}](<{base}/{folder}/heatmap-cells.csv>)"
                        for label, folder in [("A", "delay"), ("B", "trace3"), ("C", "trace10")])
    two = two.replace("\r", "").replace("Review candidate · 29 December 2026",
        "Main working proof · 29 December 2026 · [SVG](figure-02.svg) · [PNG](figure-02.png) · "
        "[Display record](manifest.json)")
    two = two.replace("**d–i**", "Read `contributing_fish` by acquisition cue, group and second "
                      "in the cell tables for " + counts + ". A positive speed alone cannot supply "
                      "a cell when the trial lacks a defined baseline.\n\n**d–i**")
    two += (
        "\n## Reading the comparisons\n\n"
        "In E, the median early Test minus late Pre change was −0.094 for 75 conditioned fish "
        "and −0.001 for 69 controls (Holm-adjusted p = 0.00112). In D the within-Delay early "
        "versus late Test p changed from 0.0197 to 0.0770 without margins. In F the early Test "
        "comparison (p = 0.0234) and the difference in paired changes (p = 0.0653) answer "
        "different questions. [Tests at both margins](<" + base + "/holm18.csv>).\n\n"
        "Marks in G–I refer to the group gap. In H at Test 1 the smoothed gap is 0.111 "
        "[0.024, 0.198] log units. Its change from mean Pre is 0.074 [−0.011, 0.158]. "
        "The unsmoothed change excludes zero on Test 1–4. "
        "[H contrasts](<" + base + "/trace3/trial-contrasts.csv>) · "
        "[S12, both comparisons](figure-s12.png).\n\n"
        "The historical column heading `Fish median response / baseline` in the block files "
        "stores a median log difference. Use `arithmetic_ratio` in the event ledger for ratios. "
        "The `above` and `below` fields in block-summaries.csv describe the earlier ±0.40 view. "
        "Use the [display counts](../delay-trace-20261229-v13/manifest.json) for ±0.30.\n")
    return first.encode(), two.encode()


def build():
    first, second, contrast, legend1, legend2, inputs = source()
    styles = {s: inspect_style(data, s) for s, data in [("1", first), ("2", second)]}
    for s, style in styles.items():
        require(style["status"] != "unverified", f"Missing style reference {s}: {style.get('reason')}")
    files, record = render({"figure-01": first, "figure-02": second, "figure-s12": contrast})
    for name in ("figure-01", "figure-02"):
        require(record["frames"][name]["axes"], f"Missing geometry {name}")
    files["figure-01.svg"], files["figure-02.svg"] = first, second
    files["figure-01-legend.md"], files["figure-02-legend.md"] = legends(legend1, legend2)
    meta = dict(version=OUT.name, utc=datetime.now(timezone.utc).isoformat(),
                command=[sys.executable, "-B", "-X", "utf8", "-m", "scripts.paper.shared.main_proof", "--save"],
                head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                status="Primary working proof only. No refit, freeze, cohort adjudication or release.",
                inputs=inputs, style=styles, renderer=record,
                evidence={"E": "42,273 signed samples, same 5 x series and segment breaks, −1 to 6. "
                                "Grey dashed reference behind the trace identifies zero.",
                          "G-I": "Display v13 with an additional legend key outside data panels.",
                          "S12": "Unmodified authenticated contrasts SVG. Legend with Figure 2.",
                          "analysis": population.VERSION},
                files={k: digest(v) for k, v in files.items()})
    return files, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.save:
        require(not local(OUT).exists(), "Keep prior proofs")
    files, meta = build()
    if args.save:
        for item, sha in meta["inputs"].items():
            require(digest(local(Path(item)).read_bytes()) == sha, f"Changed during render {item}")
        local(OUT).mkdir()
        for name, raw in files.items():
            with local(OUT / name).open("xb") as stream:
                stream.write(raw)
            require(digest((OUT / name).read_bytes()) == meta["files"][name], name)
        with local(OUT / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(meta, stream, indent=2, ensure_ascii=False)
        require(json.loads((OUT / "manifest.json").read_bytes())["files"] == meta["files"], "Manifest")
        print(OUT, digest((OUT / "manifest.json").read_bytes()))
    print({k: (v["status"], list(v["differences"])) for k, v in meta["style"].items()})
    print(meta["files"])


if __name__ == "__main__":
    main()

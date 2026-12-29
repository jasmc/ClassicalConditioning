"""Verify the revision against archived art and replay the integer 700 Hz event clock."""
import argparse
import base64
import hashlib
import io
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).absolute().parents[4]))
from scripts.paper.figure_01.panels_f_g_h import refresh_us_companion as build


def pixels(image):
    uri = next(v for k, v in image.attrib.items() if k.endswith("href"))
    with Image.open(io.BytesIO(base64.b64decode(uri.split(",")[1], validate=True))) as im:
        return np.asarray(im.convert("RGB"))


def replay(fish, events, bins, products):
    """Use integer ticks, a separate grouping implementation and fresh stimulus identities."""
    def bound(name):
        path, = [Path(p) for p in products if p.endswith(f"{fish}\\compact\\{name}")]
        return path

    epoch = json.loads(bound("figure-inputs.json").read_bytes())["capture_epoch_ms"]
    values = pd.read_parquet(bound("figure-positive-bout-vigor.parquet"))
    log_speed = np.log(values[build.original.SIGNAL].to_numpy(dtype=float))
    grid = values.FrameID.to_numpy(dtype=np.int64) * 10
    ledger = pd.read_parquet(bound("stimulus-events.parquet")).sort_values("Beg")
    pulses = ledger.loc[ledger.Type.eq("Reinforcer")].reset_index(drop=True)
    cues = ledger.loc[ledger.Type.eq("Cycle"), ["Beg", "End"]].to_numpy()
    np.testing.assert_array_equal(events.logged_us_onset_ms, pulses.Beg.iloc[15:78])
    np.testing.assert_array_equal(events.logged_us_end_ms, pulses.End.iloc[15:78])
    for event in events.itertuples():
        relative = cues - event.logged_us_onset_ms
        guides = relative[((relative >= -20000) & (relative < 20000)).any(axis=1)] / 1000
        np.testing.assert_array_equal(guides.flatten(), np.array(json.loads(event.display_cs_edges_s)).flatten())
        a, b = 1000 * event.baseline_start_s, 1000 * event.baseline_end_s
        overlap = np.maximum(0, np.minimum(relative[:, 1], b) - np.maximum(relative[:, 0], a))
        np.testing.assert_equal(overlap.sum(), event.baseline_cs_overlap_ms)
        np.testing.assert_array_equal(np.flatnonzero(overlap) + 1, json.loads(event.baseline_cs_ordinals))
        row = bins.loc[bins.us_ordinal.eq(event.us_ordinal)]
        ticks = grid - 7 * (event.logged_us_onset_ms - epoch)
        eligible = (ticks >= a * 7) & (ticks < 140000)
        decoded = pd.Series(log_speed[eligible]).groupby(ticks[eligible] // 7000)
        cell = decoded.agg(["median", "size"]).reindex(row.bin_start_s)
        np.testing.assert_array_equal(cell["size"].fillna(0), row.eligible_frames)
        np.testing.assert_allclose(cell["median"], row.log_vigor_median, rtol=0, atol=1e-12)
        baseline = cell["median"].iloc[:15].dropna()
        center = baseline.median()
        mad = (baseline - center).abs().median()
        z = (cell["median"] - center) * .6744897501960817 / mad
        np.testing.assert_allclose(z, row.robust_z, rtol=0, atol=1e-10)


# v02 predates catalogue v06. Authenticate its producer in Git and pin the
# compatible selector separately. Every other source still uses its run digest.
V02 = "figure-01-us-companion-20261229-v02"
V02_MANIFEST = "7baaeea75c13292fd650c952fd30239a6f6703fb7da46561816e4ccf30dea102"
V02_COMMIT = "1ea0a9f10e5e0c4d9a4c43bc794ad82e9a03f428"
COMPATIBLE_BUILDER = "a32a00a9553ced8fea11f7b8ca69d4e3400166ae568f27fe554628345b430f0d"


def check_sources(version, data, sources):
    receipt = data / "manifest.json"
    if version == V02:
        build.original.check(receipt, V02_MANIFEST, sources)
    run = json.loads(receipt.read_bytes())
    builder = Path(build.__file__).absolute()
    for key, digest in run["sources"].items():
        path = Path(key)
        if version == V02 and path == builder:
            artifact = f"{V02_COMMIT}:{builder.relative_to(build.ROOT).as_posix()}"
            saved = subprocess.check_output(["git", "cat-file", "blob", artifact], cwd=build.ROOT)
            build.require(hashlib.sha256(saved).hexdigest() == digest, "Changed historical builder")
            build.original.check(builder, COMPATIBLE_BUILDER, sources)
        else:
            build.original.check(path, digest, sources)
    for name, digest in run["files"].items():
        build.original.check(data / name, digest, sources)
    return run


def verify(version):
    data = build.DATA / version
    study = build.SUPPLEMENTS / version
    proof = json.loads((study / "style.json").read_bytes())
    sources = {}
    run = check_sources(version, data, sources)
    selected = build.select_fish(sources)
    for example, recorded in zip(selected, run["examples"], strict=True):
        build.require(all(recorded[key] == value for key, value in example.items()),
                      f"Roster or release status changed for {example['fish']}")
    examples = pd.read_csv(data / "examples.csv")
    np.testing.assert_array_equal(examples.key, [item["key"] for item in selected])
    bins = pd.read_csv(data / "us-bins.csv", float_precision="round_trip")
    events = pd.read_csv(data / "us-events.csv")
    views = {}
    for role, count in (("us", 3), ("cs-us", 6)):
        svg = study / f"{version}-{role}.svg"
        views[role] = ET.parse(build.original.check(svg, proof[svg.name]["svg_sha256"], sources))
        groups = views[role].findall(".//{*}g")
        build.require(len(groups) == count and len({node.get("id") for node in groups}) == count,
                      "Heatmap groups are incomplete")
        build.require(len(views[role].findall(".//{*}image")) == count + 1, "Missing raster or colour key")

    def matrix(role, panel):
        return pixels(views[role].find(f".//*[@id='{panel}']/{{*}}image"))

    def frozen(name):
        review = json.loads((build.EXAMPLES / "manifest.json").read_bytes())
        key, = [k for k in review["inputs"] if k.endswith(name)]
        return ET.parse(build.original.check(Path(key), review["inputs"][key], sources))

    fgh = frozen("panels-f-g-h-20261215-v01.svg")
    strips = frozen("panels-d-e-20261215-v02.svg")
    palette = pixels(views["us"].findall(".//{*}image")[-1])[0]
    summary = {}
    for entry in examples.itertuples():
        fish = entry.fish
        rows = events.loc[events.fish.eq(fish)]
        table = bins.loc[bins.fish.eq(fish)]
        np.testing.assert_array_equal(rows.us_ordinal, np.arange(16, 79))
        np.testing.assert_array_equal(rows.phase, ["Pre"] * 3 + ["Train"] * 46 + ["Test"] * 14)
        build.require(rows.onset_status.eq("supported").all() and rows.baseline_scale.gt(0).all()
                      and rows.baseline_other_us_onsets_ms.eq("[]").all(), "Inspect changed baseline or support")
        replay(fish, rows, table, sources)
        # Relettering moved source H/F/G to displayed F/G/H. Use the actual image transform.
        cs = matrix("cs-us", "cs-" + entry.panel)
        old_id = {"F": "h", "G": "f", "H": "g"}[entry.panel]
        raw = pixels(fgh.find(f".//*[@id='edit-FGH-fig1__{old_id}__heatmap__vigor-cells']"))
        yy = ((np.arange(90) + .5) * len(raw) / 90).astype(int)
        xx = ((np.arange(40) + .5) * raw.shape[1] / 40).astype(int)
        np.testing.assert_array_equal(raw[yy[:, None], xx][::-1], cs)
        if entry.panel == "H":
            for trial in build.original.TRIALS:
                for j, colour in enumerate(cs[trial - 5]):
                    strip = strips.find(f".//*[@id='edit-E-trial-{trial}-bin-{j}']")
                    build.require(strip.get("fill").lower() == "#" + bytes(colour).hex(), "Panel E strip differs")
        us = matrix("us", "us-" + entry.panel)
        np.testing.assert_array_equal(us, matrix("cs-us", "us-" + entry.panel))
        z = table.loc[table.is_displayed].pivot(
            index="us_ordinal", columns="bin_start_s", values="robust_z"
        ).to_numpy()
        valid = np.isfinite(z)
        np.testing.assert_array_equal(us[~valid], 0)
        np.testing.assert_array_equal(us[valid], palette[np.clip(np.floor((z[valid] + 2) * 64), 0, 255).astype(int)])
        overlap = rows.baseline_cs_overlap_ms.loc[rows.baseline_cs_overlap_ms.gt(0)]
        summary[fish] = dict(rows=len(rows), supported=int(rows.onset_status.eq("supported").sum()),
                             finite_baseline_bins=[int(rows.baseline_finite_bins.min()), int(rows.baseline_finite_bins.max())],
                             cs_overlap_rows=len(overlap), overlap_ms=[int(overlap.min()), int(overlap.max())] if len(overlap) else [],
                             defined=int(valid.sum()), missing=int((~valid).sum()), beyond_limits=int((abs(z) > 2).sum()),
                             paired=int(rows.paired_cs_ordinal.count()), cs_cells=int(cs.shape[0] * cs.shape[1]),
                             us_cells=int(z.size), replay_bins=len(table))
    report = dict(checked_utc=datetime.now(timezone.utc).isoformat(), command=sys.orig_argv, version=version,
                  checker_sha256=build.original.sha(Path(__file__)), examples=summary,
                  run_sha256=build.original.sha(data / "manifest.json"),
                  files={p.name: build.original.sha(p) for p in study.iterdir() if p.suffix in (".svg", ".png")},
                  e_colours_verified=len(build.original.TRIALS) * 40,
                  checks="Integer-frame recomputation for every supported event, medians, counts, robust "
                         "scores, event and CS timings, paired SVG matrices, frozen CS rasters and panel E colours.")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--save", action="store_true", help="Write verification.json once for this revision")
    args = parser.parse_args()
    build.require(re.fullmatch(r"figure-01-us-companion-[0-9]{8}-v[0-9]{2}", args.version), "Bad revision")
    result = verify(args.version)
    if args.save:
        with (build.SUPPLEMENTS / args.version / "verification.json").open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2, allow_nan=False)
    print(json.dumps(result["examples"], indent=2))

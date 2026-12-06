"""Build the US companion to the receipt-bound 4 December 2026 Figure 1 draft."""

import argparse
import base64
import hashlib
import html
import io
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from classical_conditioning.analysis.review.bout_block_review import read_windows
from classical_conditioning.config.protocols import SESSION
from classical_conditioning.figures.presentation_profiles import load_presentation_profile
from classical_conditioning.ingestion.protocol_verification import evaluate_protocol
from classical_conditioning.preprocessing.frame_clock import (
    attach_grid_onset_status,
    frame_clock,
    verify_frame_identity,
)

EXAMPLES = (
    ("F", "h", "Control", "20221115_09", (-25, -10)),
    ("G", "f", "Delay", "20221115_07", (-25, -10)),
    ("H", "g", "3sTrace", "20230419_10", (-28, -13)),
)
TRIALS = (10, 17, 63, 66, 93)
REPLAY_ORDINALS = (16, 19, 41, 64, 78)
WINDOW = (-20, 20)
MAD_NORMAL = 0.6744897501960817
SIGNAL = "legacy_distal_angular_speed_rad_per_ms"
GENERATION = "grid700-bw40-max20-thr2-gap20-dur40-sg7-v1"
RECEIPT_SHA = "d6cd04a304754c6624387dfd6452c898a3aed1ed9a28b6541b1a5ad44ee38c1e"
HREF = "{http://www.w3.org/1999/xlink}href"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, expected, sources):
    if sha(path) != expected:
        raise ValueError(f"Receipt digest mismatch: {path}")
    sources[str(path)] = expected
    return path


def colour_index(z):
    return np.minimum((np.clip((z + 2) / 4, 0, 1) * 256).astype(int), 255)


def authenticate_cs(draft, sources):
    receipt = json.loads(check(draft / "review-selection.json", RECEIPT_SHA, sources).read_bytes())
    paths = {name: check(draft / name, receipt["sha256"][name], sources)
             for name in ("figure-1-grid700.svg", "heatmaps.parquet", "inputs.json", "legend.md")}
    nodes = {node.get("id"): node for node in ET.parse(paths["figure-1-grid700.svg"]).iter()}
    table = pd.read_parquet(paths["heatmaps.parquet"])
    matrices, palette = {}, {}
    for panel, source, _, fish, _ in EXAMPLES:
        rows = table.loc[table.panel.eq(panel)]
        if set(rows.fish) != {fish} or set(rows.tracking_support_version) != {GENERATION}:
            raise ValueError(f"Unexpected CS source for panel {panel}")
        z = rows.pivot(index="acquisition_trial", columns="bin_index", values="robust_z")
        np.testing.assert_array_equal(z.index, np.arange(5, 95))
        np.testing.assert_array_equal(z.columns, np.arange(40))
        z = z.to_numpy()
        node = nodes[f"edit-FGH-fig1__{source}__heatmap__vigor-cells"]
        encoded = node.get(HREF).split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as im:
            raster = np.asarray(im.convert("RGB"))
        height, width = raster.shape[:2]
        yy = ((np.arange(90) + .5) * height / 90).astype(int)
        xx = ((np.arange(40) + .5) * width / 40).astype(int)
        cells = raster[yy[:, None], xx][::-1]
        matrices[panel] = cells
        valid = np.isfinite(z)
        np.testing.assert_array_equal(cells[~valid], 0)
        for index, rgb in zip(colour_index(z[valid]), cells[valid]):
            colour = bytes(rgb)
            if palette.setdefault(index, colour) != colour:
                raise ValueError(f"CS raster disagrees with colour index {index}")
    if set(palette) != set(range(256)):
        raise ValueError("The CS source does not identify all 256 palette colours")
    for trial in TRIALS:
        for bin_id, rgb in enumerate(matrices["H"][trial - 5]):
            assert nodes[f"edit-E-trial-{trial}-bin-{bin_id}"].get("fill") == "#" + bytes(rgb).hex()
    return matrices, np.array([list(palette[i]) for i in range(256)], dtype=np.uint8), paths


def event_tables(protocol):
    cs = protocol.loc[protocol.Type.eq("Cycle")].sort_values("Beg").reset_index(drop=True)
    us = protocol.loc[protocol.Type.eq("Reinforcer")].sort_values("Beg").reset_index(drop=True)
    if (len(cs), len(us)) != (SESSION.cs_count, SESSION.complete_us_count):
        raise ValueError("Source does not match the complete Figure 1 protocol")
    for events in (cs, us):
        events["ordinal"] = np.arange(1, len(events) + 1)
        if events.Beg.duplicated().any() or events.End.le(events.Beg).any():
            raise ValueError("Duplicate onsets or invalid stimulus intervals")
    phases = np.repeat(("Priming", "Pre", "Train", "Test"),
                       [phase.us_count for phase in SESSION.phases])
    return cs, us.iloc[:SESSION.regular_us_count].assign(phase=phases).query("phase != 'Priming'")


def quantify_row(offsets, log_vigor, anchor, baseline, supported, replay):
    edges = np.arange(min(WINDOW[0], baseline[0]), WINDOW[1] + 1)
    bounds = anchor + edges * 1000
    cuts = np.searchsorted(offsets, bounds, side="left")
    counts = np.diff(cuts) if supported else np.zeros(len(edges) - 1, dtype=int)
    medians = np.array([np.median(log_vigor[a:b]) if n else np.nan
                        for a, b, n in zip(cuts[:-1], cuts[1:], counts)])
    if replay:
        for left, right, count, median in zip(bounds[:-1], bounds[1:], counts, medians):
            direct = log_vigor[(offsets >= left) & (offsets < right)]
            assert direct.size == count
            np.testing.assert_equal(median, np.median(direct) if direct.size else np.nan)
    baseline_bins = (edges[:-1] >= baseline[0]) & (edges[:-1] < baseline[1])
    finite = medians[baseline_bins & np.isfinite(medians)]
    center = np.median(finite) if finite.size else np.nan
    scale = np.median(np.abs(finite - center)) / MAD_NORMAL if finite.size else np.nan
    z = (medians - center) / scale if np.isfinite(scale) and scale > 0 else np.full_like(medians, np.nan)
    if scale > 0:
        norm = z[baseline_bins & np.isfinite(z)]
        np.testing.assert_allclose(
            [np.median(norm), np.median(np.abs(norm)) / MAD_NORMAL], [0, 1], atol=1e-12
        )
    return pd.DataFrame({
        "bin_start_s": edges[:-1], "bin_end_s": edges[1:], "eligible_frames": counts,
        "log_vigor_median": medians, "robust_z": z, "is_baseline": baseline_bins,
        "is_displayed": edges[:-1] >= WINDOW[0],
    }), int(finite.size), center, scale


def build_recording(membership, binding, sources):
    panel, _, condition, fish, baseline = membership
    summary = next(Path(p) for p in binding if Path(p).name == "matched-panel-summary.json")
    saved = json.loads(check(summary, binding[str(summary)], sources).read_bytes())
    bound = saved["inputs"]["current"]
    paths = {key: check(Path(entry["path"]), entry["sha256"], sources)
             for key, entry in bound.items()}
    protocol = attach_grid_onset_status(
        pd.read_parquet(paths["protocol"]), paths["capture_alignment"], bound["capture_alignment"]["sha256"]
    )
    cues, us = event_tables(protocol)
    all_us = protocol.loc[protocol.Type.eq("Reinforcer")].sort_values("Beg")
    pairs = {}
    if condition != "Control":
        review = evaluate_protocol(protocol, fish)
        pairs = {entry["us_ids"][0]: entry["cs"] for entry in review["training_pairs"]
                 if not entry["catch"] and len(entry["us_ids"]) == 1}
        if set(pairs) != set(us.loc[us.phase.eq("Train"), "ordinal"]):
            raise ValueError(f"Training US pairing is ambiguous for {fish}")
    window_start = 1000 * min(WINDOW[0], baseline[0])
    intervals = [(int(t) + window_start, int(t) + WINDOW[1] * 1000)
                 for t in us.loc[us.GridOnsetStatus.eq("supported"), "Beg"]]
    metrics = read_windows(paths["candidate_frames"], ["FrameID", SIGNAL], intervals)
    movement = read_windows(paths["movement_state"], ["FrameID", "valid", "moving", "bout_id"], intervals)
    verify_frame_identity(metrics, movement)
    offsets, epoch = frame_clock(metrics)
    speed = metrics[SIGNAL].to_numpy()
    eligible = movement.valid & movement.moving & movement.bout_id.gt(0) & np.isfinite(speed) & (speed > 0)
    offsets, log_vigor = offsets[eligible], np.log(speed[eligible])
    events, bins = [], []
    for event in us.itertuples(index=False):
        supported = event.GridOnsetStatus == "supported"
        ordinal = event.ordinal
        quant, n, center, scale = quantify_row(
            offsets, log_vigor, int(event.Beg) - epoch, baseline, supported,
            replay=supported and ordinal in REPLAY_ORDINALS,
        )
        lo, hi = (int(event.Beg) + 1000 * edge for edge in baseline)
        cs_overlap = cues.loc[cues.Beg.lt(hi) & cues.End.gt(lo)]
        other_us = all_us.loc[all_us.Beg.lt(hi) & all_us.End.gt(lo)]
        guides = cues.loc[(cues.Beg.ge(event.Beg + 1000 * WINDOW[0]) & cues.Beg.lt(event.Beg + 1000 * WINDOW[1]))
                          | (cues.End.ge(event.Beg + 1000 * WINDOW[0]) & cues.End.lt(event.Beg + 1000 * WINDOW[1]))]
        events.append({
            "panel": panel, "condition": condition, "fish": fish, "us_ordinal": ordinal,
            "phase": event.phase, "onset_status": event.GridOnsetStatus,
            "logged_us_onset_ms": int(event.Beg), "logged_us_end_ms": int(event.End),
            "paired_cs_ordinal": pairs.get(ordinal), "baseline_start_s": baseline[0],
            "baseline_end_s": baseline[1], "baseline_finite_bins": n,
            "baseline_center": center, "baseline_scale": scale,
            "baseline_cs_ordinals": cs_overlap.ordinal.tolist(),
            "baseline_cs_overlap_ms": int((cs_overlap.End.clip(upper=hi) - cs_overlap.Beg.clip(lower=lo)).sum()),
            "baseline_other_us_onsets_ms": other_us.Beg.tolist(),
            "display_cs_edges_s": [[(int(cue.Beg) - int(event.Beg)) / 1000,
                                    (int(cue.End) - int(event.Beg)) / 1000]
                                   for cue in guides.itertuples(index=False)] if supported else [],
        })
        bins.append(quant.assign(fish=fish, us_ordinal=ordinal))
    rows = pd.DataFrame(events)
    rows["paired_cs_ordinal"] = rows.paired_cs_ordinal.astype("Int64")
    return rows, pd.concat(bins, ignore_index=True)


def png_uri(rgb):
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def render(matrices, events, palette, profile, comparison):
    styles = profile.contract["styles"]
    guide = profile.contract["colors"]
    font = profile.contract["typography"]["family"]
    axis = styles["spine"]["linewidth_pt"]
    width, height = (519, 593) if comparison else (519, 216)
    buf = [f'<svg xmlns="http://www.w3.org/2000/svg" width="183mm" height="{height * 183 / width:.4f}mm" '
           f'viewBox="0 0 {width} {height}" font-family="{font},sans-serif" role="img">'
           f'<title>{"CS- and US-aligned example fish" if comparison else "US-aligned example fish"}</title>',
           '<rect width="100%" height="100%" fill="white"/>']

    def label(x, y, value, style="tick_label", anchor="middle", rotation=None):
        size = styles[style]["font_size_pt"]
        weight = styles[style].get("font_weight", "normal")
        transform = "" if rotation is None else f' transform="rotate({rotation} {x} {y})"'
        buf.append(f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}"{transform}>{html.escape(str(value))}</text>')

    def line(x1, y1, x2, y2, colour="#000", weight=axis, extra=""):
        buf.append(f'<path d="M{x1:.3f},{y1:.3f} L{x2:.3f},{y2:.3f}" stroke="{colour}" '
                   f'stroke-width="{weight}" {extra}/>')

    def plot(panel, name, alignment, x, y, w, h):
        data = matrices[(panel, alignment)]
        row_h = h / len(data)
        expected = {"F": None, "G": 9, "H": 13}[panel]
        x_at = lambda second: x + (second - WINDOW[0]) * w / 40
        buf.append(f'<g id="{alignment.lower()}-{panel}"><title>{name} {alignment}-aligned</title>'
                   f'<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none" '
                   f'style="image-rendering:pixelated" href="{png_uri(data)}"/>')
        label(x + w / 2, y - 6, name, "title")
        if alignment == "US":
            rows = events[panel]
            row_ids = rows.us_ordinal.tolist()
            boundaries = [sum(rows.phase.eq("Pre")), sum(rows.phase.isin(["Pre", "Train"]))]
            for index, edges in enumerate(rows.display_cs_edges_s):
                top = y + index * row_h
                for start, end in edges:
                    for second, colour in ((start, guide["cs"]), (end, "#87d69d")):
                        if WINDOW[0] <= second < WINDOW[1]:
                            line(x_at(second), top, x_at(second), top + row_h, colour, .55)
            line(x_at(0), y, x_at(0), y + h, "#fff", 1.15)
            line(x_at(0), y, x_at(0), y + h, guide["us"], .65)
            ticks = (16, 30, 45, 60, 78)
        else:
            row_ids = list(range(1, 91))
            boundaries = [10, 60]
            ticks = (1, 15, 30, 45, 60, 75, 90)
            for second in (0, 10):
                line(x_at(second), y, x_at(second), y + h, guide["cs"], .7,
                     'stroke-dasharray="2 1"' if second else "")
            if expected is not None:
                line(x_at(expected), y + 10 * row_h, x_at(expected), y + 60 * row_h, guide["us"], .65,
                     'stroke-dasharray="1 1"')
            if panel == "H":
                for trial in TRIALS:
                    center = y + (trial - 4.5) * row_h
                    buf.append(f'<path d="M{x-2},{center:.3f} l-3,-1.2 v2.4 Z" fill="#222"/>')
        for boundary in boundaries:
            line(x, y + row_h * boundary, x + w, y + row_h * boundary, "#fff", .7)
        phase_starts = [0, *boundaries]
        phase_ends = [*boundaries, len(data)]
        for phase, first, last in zip(("Pre", "Train", "Test"), phase_starts, phase_ends):
            label(x + w + 4, y + .5 * (first + last) * row_h + 2, phase, anchor="start")
        for tick in ticks:
            center = y + (row_ids.index(tick) + .5) * row_h
            line(x - 2, center, x, center)
            label(x - 4, center + 2, tick, anchor="end")
        if comparison or panel == "F":
            y_label = "US ordinal" if alignment == "US" else "Displayed CS trial"
            label(x - 21, y + h / 2, y_label, "label", rotation=-90)
        buf.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="#000" stroke-width="{axis}"/>')
        for tick in (-20, -10, 0, 10, 20):
            at = x_at(tick)
            line(at, y + h, at, y + h + 2)
            label(at, y + h + 9, str(tick).replace("-", "−"))
        label(x + w / 2, y + h + 20, f"Time from {alignment} onset (s)", "label")
        buf.append("</g>")

    for i, (panel, _, name, _, _) in enumerate(EXAMPLES):
        if comparison:
            y = 41 + 174 * i
            plot(panel, name, "CS", 32, y, 198, 129)
            plot(panel, name, "US", 289, y, 198, 129)
        else:
            plot(panel, name, "US", 29 + 169 * i, 19, 123, 146)
    bar_x, bar_y, bar_w = (195, height - 19, 129)
    buf.append(f'<image x="{bar_x}" y="{bar_y}" width="{bar_w}" height="5" preserveAspectRatio="none" '
               f'href="{png_uri(palette[None, :, :])}"/>')
    label(width / 2, bar_y - 4, "Robust z-score", "label")
    for tick, x in zip(("−2", "0", "2"), (bar_x, bar_x + bar_w / 2, bar_x + bar_w)):
        label(x, bar_y + 12, tick)
    buf.append("</svg>")
    return "\n".join(buf)


LEGEND = """US-aligned vigor in the three Figure 1 example fish

Control (20221115_09), Delay (20221115_07), and fixed 3sTrace (20230419_10)
use the recording-level 700 Hz capture-clock grid, 40 Hz Butterworth bout
detector and seven-sample cubic Savitzky–Golay vigor pipeline used for Figure 1.
Rows show logged US events in acquisition order (US 16–78), including unpaired
control pulses. Phase labels mark pre-training, training and testing. Priming
and the terminal viability pulse are excluded. The purple line marks logged US
onset. Dark and light green marks indicate logged CS onset and end, respectively,
within the displayed window. Left-axis values are acquisition US ordinals.

Each cell is the median natural log of finite positive supported within-bout
angular speed in a one-second bin. For each US event, the baseline is
[−25, −10) s for Control and Delay and [−28, −13) s for 3sTrace, relative to US
onset. The normalization subtracts the median of finite baseline-bin medians
and divides by their MAD / 0.6744897501960817. The baseline uses the full
interval. Colours saturate at ±2 robust z-score units. Black indicates an
undefined cell, including all cells when baseline spread is missing or zero.
Logged stimulus overlap is retained and documented in the event table.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", type=Path, required=True, help="Authenticated 4 December draft directory")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the companion bundle")
    args = parser.parse_args()
    sources = {}
    cs, palette, paths = authenticate_cs(args.draft, sources)
    binding = json.loads(paths["inputs.json"].read_bytes())["recordings"]
    profile = load_presentation_profile("nature-main")
    matrices, events, tables, stats = {}, {}, [], {}
    for membership in EXAMPLES:
        panel, _, _, fish, _ = membership
        rows, bins = build_recording(membership, binding[fish], sources)
        events[panel] = rows
        tables.append(bins)
        display = bins.loc[bins.is_displayed].pivot(index="us_ordinal", columns="bin_start_s", values="robust_z")
        np.testing.assert_array_equal(display.index, rows.us_ordinal)
        np.testing.assert_array_equal(display.columns, np.arange(*WINDOW))
        values = display.to_numpy()
        valid = np.isfinite(values)
        rgb = np.zeros((*values.shape, 3), dtype=np.uint8)
        rgb[valid] = palette[colour_index(values[valid])]
        matrices[(panel, "US")] = rgb
        matrices[(panel, "CS")] = cs[panel]
        stats[fish] = {
            "rows_by_phase": rows.phase.value_counts(sort=False).to_dict(),
            "paired_training_rows": int(rows.paired_cs_ordinal.notna().sum()),
            "unsupported_ordinals": rows.loc[rows.onset_status.ne("supported"), "us_ordinal"].tolist(),
            "undefined_scale_ordinals": rows.loc[~rows.baseline_scale.gt(0), "us_ordinal"].tolist(),
            "all_cells_undefined_ordinals": display.index[~valid.any(axis=1)].tolist(),
            "cs_overlap_rows": int(rows.baseline_cs_overlap_ms.gt(0).sum()),
            "other_us_overlap_rows": int(rows.baseline_other_us_onsets_ms.map(bool).sum()),
            "defined_display_cells": int(valid.sum()),
            "display_cells_outside_colour_limits": int((np.abs(values) > 2).sum()),
            "direct_replay_ordinals": rows.loc[
                rows.us_ordinal.isin(REPLAY_ORDINALS) & rows.onset_status.eq("supported"), "us_ordinal"
            ].tolist(),
        }
    us_svg = render(matrices, events, palette, profile, comparison=False)
    paired_svg = render(matrices, events, palette, profile, comparison=True)
    for path, digest in tuple(sources.items()):
        check(Path(path), digest, sources)
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output
    (output / "us-aligned.svg").write_text(us_svg, encoding="utf-8")
    (output / "us-aligned-legend.md").write_text(LEGEND, encoding="utf-8")
    csv = pd.concat(events.values(), ignore_index=True)
    for name in ("baseline_cs_ordinals", "baseline_other_us_onsets_ms", "display_cs_edges_s"):
        csv[name] = csv[name].map(json.dumps)
    csv.to_csv(output / "us-events.csv", index=False)
    pd.concat(tables, ignore_index=True).to_csv(output / "us-bins.csv", index=False)
    paragraphs = LEGEND.strip().split("\n\n")[1:]
    caption = "".join(f"<p>{html.escape(paragraph)}</p>" for paragraph in paragraphs)
    (output / "review.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Figure 1 CS and US heatmaps</title><style>body{margin:24px auto;padding:0 12px;max-width:780px;'
        'font:15px/1.5 Arial,sans-serif;color:#1b1b1b}svg{display:block;width:100%;height:auto}'
        'h1{font-size:20px;margin:0}p{margin:0 0 12px}figcaption{margin-top:12px}'
        'figure{margin:0} a{color:#174a75}</style><main><h1>Figure 1 single-fish heatmaps</h1>'
        '<figure>' + paired_svg + '<figcaption><p>CS-aligned panels are on the left (displayed CS trial). '
        'US-aligned panels are on the right (acquisition US ordinal). The CS colours are sampled '
        'from the bound Figure 1 draft. Each alignment uses the baseline specified for it.</p>'
        + caption + '</figcaption></figure><p><a href="us-aligned.svg">Standalone US SVG</a> · '
        '<a href="us-aligned-legend.md">US legend</a> · <a href="us-events.csv">Event data</a> · '
        '<a href="us-bins.csv">Bin data</a> · <a href="verification.json">Verification</a></p></main></html>',
        encoding="utf-8",
    )
    (output / "verification.json").write_text(json.dumps({
        "figure": "Figure 1 US companion", "generation": GENERATION,
        "sources": sources, "builder_sha256": sha(Path(__file__)),
        "style_inputs": profile.inputs, "cs_payload_cells_checked": 10800,
        "exact_panel_e_colours_checked": 200, "palette_entries_verified": 256,
        "recordings": stats, "outputs": {p.name: sha(p) for p in output.iterdir()},
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

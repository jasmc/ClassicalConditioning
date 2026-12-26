"""Read-only final-size checks against the selected frozen group or assembly."""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from classical_conditioning.external_artifacts import resolve_artifact
from classical_conditioning.figure_workspace import (
    Snapshot, measured_presentation, native_presentation_width, sha,
)
from classical_conditioning.figures.presentation_profiles import ROOT, load_presentation_profile


def reference(scope, snapshot):
    """Use the figure's as-assembled selection, including its matching legend."""
    number, _, letters = scope.upper().partition(":")
    if not re.fullmatch("[1-4]", number) or not re.fullmatch("[A-Z]*", letters):
        raise ValueError("Use figure number or figure:panels, e.g. 2:G")
    path = ROOT / f"docs/paper/figures/figure-{int(number):02}/current-state.json"
    if not path.exists():
        raise ValueError(f"No approved frozen state for {scope}")
    raw = path.read_bytes()
    snapshot.bind_hashes({str(path.resolve()): sha(raw)})
    state = json.loads(raw)
    if state["figure_id"] != "fig" + number:
        raise ValueError("Wrong figure in reference state")
    if letters:
        groups = state.get("december_as_assembled_panel_freezes", {}).get("panel_groups", [])
        found = [g for g in groups if set(letters) <= set(g["panel_ids"])]
        if len(found) != 1:
            raise ValueError(f"No unique frozen panel group for {scope}")
        selected = found[0]
        art = selected["artwork"]
    else:
        selected = state.get("frozen_display", {})
        if not selected.get("working_svg"):
            raise ValueError(f"No frozen assembly for {scope}")
        art = selected["working_svg"]
    refs = {}
    for key, ref in [("svg", art), ("legend", selected["legend"]),
                     ("freeze", selected["freeze_manifest"])]:
        p = resolve_artifact(ref["path"], expected_sha256=ref["sha256"])
        if sha(p.read_bytes()) != ref["sha256"]:
            raise ValueError(f"Stale {key} for {scope}")
        snapshot.bind_hashes({str(p.resolve()): ref["sha256"]})
        refs[key] = {"path": str(p), "sha256": ref["sha256"]}
    freeze = json.loads(Path(refs["freeze"]["path"]).read_bytes())
    if freeze["figure_id"] != state["figure_id"] or not set(letters) <= {
        s.upper() for s in freeze["panel_ids"]
    }:
        raise ValueError("Frozen record is for a different scope")
    exported = {item["sha256"] for item in freeze["exports"]}
    if not {refs[key]["sha256"] for key in ("svg", "legend")} <= exported:
        raise ValueError("Artwork and legend must belong to the same frozen export")
    refs.update(scope=scope, state_sha256=sha(raw), panels=freeze["panel_ids"])
    return refs


def _measure(raw):
    node = ET.fromstring(raw)
    width = node.get("width", "")
    if width.endswith("pt") and node.get("height", "").endswith("pt"):
        for key in ("width", "height"):
            node.set(key, str(float(node.get(key)[:-2]) * 25.4 / 72) + "mm")
        mm = native_presentation_width(ET.tostring(node))
    else:
        mm = native_presentation_width(raw)
    if not 0 < mm < float("inf"):
        raise ValueError("Invalid physical width")
    return measured_presentation(raw, width_mm=mm)


def _styles(report):
    """Compare style values by graphical role, independent of sample counts."""
    values = defaultdict(set)
    for row in report["texts"]:
        context = " ".join(row["context"]).lower()
        kind = ("tick label" if re.search("[xy]tick|time-axis-", context)
                else "panel letter" if re.search(r"\bpanel-[a-z]\b", context)
                and re.fullmatch("[a-zA-Z]", row["text"]) else "label")
        family = (row["font_family"] or "unresolved").split(",")[0].strip(" '\"")
        values[kind].add((family.lower(), row["weight"], round(row["font_height_pt"], 2)))
    for row in report["strokes"]:
        widths = tuple(round(x, 2) for x in row["width_range_pt"])
        values["stroke"].add((row["color"].lower(), *widths))
    for row in report["ticks"]:
        values["tick"].add((round(row["length_pt"], 2), round(row["normal_width_pt"], 2)))
    return values


def _identities(rows):
    # Avoid attributing a changed value to a particular mark in an ambiguous group.
    groups = defaultdict(list)
    for row in rows:
        key = row["element_id"] or "/".join(filter(None, row["context"]))
        if key:
            groups[key].append(row)
    return {key: items[0] for key, items in groups.items() if len(items) == 1}


def _rounded(value):
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return round(value, 2) if isinstance(value, float) else value


def inferred_scope(figure_id, panel_ids=()):
    match = re.fullmatch(r"fig(?:ure)?[-_ ]?0?([1-4])", str(figure_id), re.I)
    if not match:
        return None
    ids = list(panel_ids or ())
    if ids and not all(re.fullmatch("[a-zA-Z]", key) for key in ids):
        return None
    return match[1] + (":" + "".join(ids).upper() if ids else "")


def inspect_style(svg, scope=None, *, snapshot=None):
    """Return bounded evidence, never automatic visual or scientific approval."""
    snapshot = snapshot or Snapshot([])
    snapshot.include([__file__])
    profile = load_presentation_profile("nature-main")
    snapshot.bind_hashes({str((ROOT / path).resolve()): h for path, h in profile.inputs.items()})
    result = dict(svg_sha256=sha(svg), profile="nature-main", contract=profile.inputs,
                  checker_sha256=sha(Path(__file__).read_bytes()),
                  status="unverified", differences={}, visual_review_required=True)
    try:
        if scope:
            result["requested_scope"] = scope
            result["reference"] = reference(scope, snapshot)
        cand = _measure(svg)
        actual = _styles(cand)
        result["final_width_mm"] = cand["final_width_mm"]
        result["unresolved"] = len(cand["unresolved"])
        if not scope:
            result["reason"] = "Select a comparable frozen panel or document a new plot type."
            result["measured"] = {k: sorted(v)[:12] for k, v in actual.items()}
            return result
        ref = _measure(Path(result["reference"]["svg"]["path"]).read_bytes())
        expected = _styles(ref)
        result["reference_width_mm"] = ref["final_width_mm"]
        # The same element can drift to a size already used by another role.
        for kind, fields in (("texts", ("font_height_pt", "font_family", "weight")),
                             ("ticks", ("length_pt", "normal_width_pt")),
                             ("strokes", ("width_range_pt", "color"))):
            baseline = _identities(ref[kind])
            candidate = _identities(cand[kind])
            for field in fields:
                changes = []
                for key in sorted(candidate.keys() & baseline.keys()):
                    before, after = baseline[key][field], candidate[key][field]
                    if _rounded(before) != _rounded(after):
                        changes.append([key, before, after])
                if changes:
                    result["differences"][field] = changes[:12]
        result["unresolved"] += len(ref["unresolved"])
        claims = [re.fullmatch(r"(?:figure-([0-9]+)-layout|panel)-([a-zA-Z])",
                               node.get("id", "")) for node in ET.fromstring(svg).iter()]
        claimed = {m[2].upper() for m in claims if m}
        if any(m and m[1] and int(m[1]) != int(scope.split(":")[0]) for m in claims):
            result["differences"]["scope"] = sorted(claimed)
        requested = set(scope.upper().partition(":")[2])
        allowed = {s.upper() for s in result["reference"]["panels"]}
        if claimed and (not claimed <= allowed or not requested <= claimed):
            result["differences"]["scope"] = sorted(claimed)
        result["compared"] = sorted(actual.keys() & expected.keys())
        result["unmatched_reference_roles"] = sorted(expected.keys() - actual.keys())
        for role, styles in actual.items():
            novel = styles - expected.get(role, set())
            if novel:
                result["differences"][role] = dict(candidate=sorted(novel)[:12],
                                                   reference=sorted(expected.get(role, []))[:12])
        if not result["compared"] or result["unresolved"] or result["unmatched_reference_roles"]:
            result["reason"] = "Insufficient comparable roles or unresolved SVG styles."
        elif result["differences"]:
            result["status"] = "review differences"
        else:
            result["status"] = "measured styles consistent"
        return result
    except (ValueError, KeyError, TypeError, OSError, ET.ParseError, ArithmeticError) as error:
        result["reason"] = str(error)
        return result
    finally:
        snapshot.check()


def publication_check(svg, scope, snapshot, exception=None):
    result = inspect_style(svg, scope, snapshot=snapshot)
    if result["status"] != "measured styles consistent":
        if not exception or not exception.strip() or "scope" in result["differences"]:
            raise ValueError("Frozen style review required. Resolve or document the difference. "
                             + json.dumps(result, ensure_ascii=False))
        result["review_exception"] = exception.strip()
    return result


def _comparison_html(review):
    from html import escape

    status = escape(review["status"])
    if "reference" not in review:
        return (f'<p>Frozen style review · {status}. '
                + escape(review["reason"]) + '</p>').encode()
    ref = review["reference"]
    uri = escape(Path(ref["svg"]["path"]).as_uri(), quote=True)
    legend = escape(Path(ref["legend"]["path"]).as_uri(), quote=True)
    scope = escape(ref["scope"])
    return (f'<details><summary>Compare at final size with frozen {scope} · {status}</summary>'
            f'<a href="{legend}">Frozen legend</a>'
            '<div style="display:flex;overflow:auto;align-items:flex-start;gap:12mm">'
            '<img style="flex:none;max-width:none" src="preview.svg" alt="Candidate">'
            f'<img style="flex:none;max-width:none" src="{uri}" alt="Frozen reference">'
            '</div></details>').encode()


def write_preview(svg, legend, directory, *, style_reference=None, **options):
    """Review the saved compact SVG before publishing the complete preview directory."""
    from classical_conditioning.figures.preview import write_preview as render
    from classical_conditioning.operations.candidate_paths import candidate_directory

    destination = candidate_directory(directory)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "bundle"
        snapshot = Snapshot([__file__])
        manifest = render(svg, legend, staging, **options)
        record = json.loads(manifest.read_bytes())
        for item in [*record["inputs"], *record["sources"]]:
            snapshot.bind_hashes({str(Path(item["path"]).resolve()): item["sha256"]})
        saved = (staging / "preview.svg").read_bytes()
        review = inspect_style(saved, style_reference, snapshot=snapshot)
        record["style_review"] = review
        page = staging / "preview.html"
        html = page.read_bytes()
        body, end, tail = html.rpartition(b"</main>")
        if not end:
            raise ValueError("Unexpected preview template")
        page.write_bytes(body + _comparison_html(review) + end + tail)
        for item in record["artifacts"]:
            digest = sha((staging / item["path"]).read_bytes())
            if item["path"] == "preview.html":
                item["sha256"] = digest
            elif digest != item["sha256"]:
                raise ValueError("Changed preview artifact")
        manifest.write_bytes((json.dumps(record, indent=2, allow_nan=False) + "\n").encode())
        snapshot.check()
        if destination.exists():
            raise FileExistsError(destination)
        staging.rename(destination)
    return destination / manifest.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--reference", help="Frozen scope such as 2:G or 1:B")
    args = parser.parse_args()
    result = inspect_style(args.candidate.read_bytes(), args.reference)
    print(json.dumps(result, indent=2))
    if result["status"] != "measured styles consistent":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

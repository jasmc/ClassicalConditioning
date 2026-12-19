"""Stage an Explorer figure library and an offline packet from exact freeze releases."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

try:
    from . import collection
except ImportError:
    import collection


ROOT = collection.ROOT
FIGURE_NUMBERS = (1, 2)


def load_figure(number, snapshot):
    figure_id = f"fig{number}"
    state_path = ROOT / f"docs/paper/figures/figure-{number:02}/current-state.json"
    state_ref = collection.reference(state_path)
    state = json.loads(collection.authenticate(state_ref, snapshot, allow_historical=False))
    frozen = state["frozen_display"]
    release_refs = [
        ref for ref in state["scientific_selection"]["records"]
        if ref["path"].endswith("-release.json")
    ]
    matches = []
    for ref in release_refs:
        release = json.loads(collection.authenticate(ref, snapshot, allow_historical=False))
        assembly = release.get("assembly", {})
        if (
            release.get("figure_id") == figure_id
            and release.get("whole_figure_frozen") is True
            and all(assembly.get(role, {}).get("sha256") == frozen[state_role]["sha256"]
                    for role, state_role in (
                        ("artwork", "working_svg"), ("legend", "legend"),
                        ("freeze_manifest", "freeze_manifest"),
                    ))
        ):
            matches.append((ref, release))
    if len(matches) != 1:
        raise ValueError(f"{figure_id}: expected exactly one matching whole-figure release")
    release_ref, release = matches[0]
    assembly = release["assembly"]
    panel_ids = [panel for group in release["panels"] for panel in group["panel_ids"]]
    if sorted(panel_ids) != sorted(assembly["panel_ids"]) or len(set(panel_ids)) != len(panel_ids):
        raise ValueError(f"{figure_id}: incomplete or overlapping panel groups")

    links = {}
    for entry, directory in [(assembly, ""), *((p, "frozen-panels") for p in release["panels"])]:
        for role in ("artwork", "legend", "freeze_manifest", "placement", "letter_placement"):
            if role in {"placement", "letter_placement"} and role not in entry:
                continue
            ref = entry[role]
            collection.authenticate(ref, snapshot, allow_historical=False)
            if role in {"artwork", "legend"}:
                target = collection.resolve_artifact(
                    ref["path"], repo=ROOT, expected_sha256=ref["sha256"], allow_historical=False,
                )
                link = Path(f"figure-{number:02}", directory, target.name + ".lnk")
                if link in links:
                    raise ValueError(f"{figure_id}: duplicate shortcut {link}")
                links[link] = str(target)

    legend = collection.authenticate(assembly["legend"], snapshot, allow_historical=False)
    legend_text = "\n".join(line.lstrip("# ").rstrip() if line.startswith("# ") else line
                            for line in legend.decode("utf-8-sig").splitlines())
    return {
        "id": figure_id,
        "state": state_ref,
        "release": release_ref,
        "svg": assembly["artwork"],
        "legend": assembly["legend"],
        "whole_figure_frozen": True,
        "scientific_status": release.get("scientific_status", frozen["status"]),
        "svg_bytes": collection.authenticate(assembly["artwork"], snapshot, allow_historical=False),
        "legend_text": legend_text,
    }, links


def write_shortcuts(folder, links):
    with tempfile.TemporaryDirectory() as temporary:
        source = Path(temporary, "links.json")
        source.write_text(json.dumps({str(folder / path): value for path, value in links.items()}),
                          encoding="utf-8")
        script = """
$ErrorActionPreference = 'Stop'
$links = Get-Content -Raw -LiteralPath $env:PAPER_FIGURE_SHORTCUTS | ConvertFrom-Json
$shell = New-Object -ComObject WScript.Shell
foreach ($entry in $links.PSObject.Properties) {
    $shortcut = $shell.CreateShortcut($entry.Name)
    $shortcut.TargetPath = $entry.Value
    $shortcut.Save()
    $actual = $shell.CreateShortcut($entry.Name).TargetPath
    if (-not (Test-Path -LiteralPath $actual) -or $actual -ne $entry.Value) {
        throw "Shortcut target verification failed: $($entry.Name)"
    }
}
"""
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                       env={**os.environ, "PAPER_FIGURE_SHORTCUTS": str(source)}, check=True)


def build(output, technical_index):
    technical_index = technical_index.resolve(strict=True)
    snapshot = collection.Snapshot([Path(__file__), Path(collection.__file__), technical_index])
    figures, links = [], {}
    for number in FIGURE_NUMBERS:
        figure, scoped_links = load_figure(number, snapshot)
        figures.append(figure)
        links.update(scoped_links)
    links[Path("technical-library.lnk")] = str(technical_index)
    packet, metadata = collection.render(figures)
    snapshot.check()

    output = output.resolve()
    output.mkdir()
    view = output / "explorer"
    view.mkdir()
    for link in links:
        (view / link).parent.mkdir(parents=True, exist_ok=True)
    write_shortcuts(view, links)
    (view / "all-paper-figures.html").write_bytes(packet)
    snapshot.check()
    manifest = {
        "mode": "staged frozen figure view",
        "collection": metadata,
        "inputs": snapshot.hashes,
        "shortcut_targets": {str(path): target for path, target in links.items()},
        "outputs": {
            str(path.relative_to(output)): collection.file_hash(path)
            for path in sorted(view.rglob("*")) if path.is_file()
        },
    }
    (output / "manifest.json").write_bytes(collection.encode(manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New pilot bundle directory")
    parser.add_argument("--technical-index", type=Path, required=True)
    args = parser.parse_args()
    build(args.output, args.technical_index)


if __name__ == "__main__":
    main()

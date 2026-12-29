"""Refresh the December Figure 2 block row from the shared event ledger, keeping the frozen template intact."""

# Retired before project imports: this recipe fixes the superseded Figure 2 pool.
if __name__ == "__main__":
    raise SystemExit("Retired Figure 2 producer. Use scripts.paper.figure_02.population for both layouts.")

from pathlib import Path
import hashlib, json, sys, subprocess
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
from scripts.paper.figure_02.trace10.trace10_panel_statistics import (
    blocks,
    separate_tests,
    VALUE,
)


def h(x):
    return hashlib.sha256(x.read_bytes()).hexdigest()


def j(x):
    return json.loads(x.read_text(encoding="utf-8-sig"))


def eq(x, y, tol=2e-11):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0, equal_nan=True)


home = Path.cwd().parent
p = home / "Processed Data/paper-behavioral-reanalysis"
f = home / "Paper Figures/Workspace/Figures"
v = f / "figure-02/assembly/versions"
a = v / "figure-02-event-windows-20261207-v1"
c = p / "cs-us-event-windows-20261207-v1"
assays = ["Delay", "3 s trace", "10 s trace"]
dirs = ["delay", "trace3", "trace10"]
fr = (
    f
    / "figure-02/frozen/figure-02-event-windows-20261216-v02/figure-02-event-windows-20261216-v02.svg"
)
legend = fr.with_name(fr.stem + "-legend.md")
out = p / "figure-02-main-pipeline-20261227-v01"
d2 = f / "figure-02/assembly/studies/main-pipeline-20261227-v01"
stem = "figure-02-main-pipeline-20261227-v01"


def authenticate():
    if not __debug__ or Path.cwd() != Path(__file__).resolve().parents[4]:
        raise RuntimeError("Run without -O from Analysis")
    from scripts.paper.figure_02.population import require_memberships, require_roster

    roster = require_roster(pd.read_csv(a / "roster.csv"))
    expected = {
        fr: "713b9e2f7e19275590c6ae61aff8dc6138b8e6369453ccef446a1cd31674ca62",
        legend: "23962808e753530d0ae9b8ba920c085336fc9a0fcb318d2151f83f66ec4c66cb",
        c
        / "manifest.json": "4ead9b0e8285ebe521c5ad9ed019e306fef18cf382f8d08accbfdbd257cd2c55",
        a
        / "manifest.json": "4018a087274275efb439445c23e0ebf0af788506cf064cb05f91a30b3c02adf4",
    }
    for path, sha in expected.items():
        assert h(path) == sha, path
    for folder in (a, c):
        for key, sha in j(folder / "manifest.json")["files"].items():
            assert h(folder / key) == sha, key
    for file in ("analysis/cs_us_windows.py", "config/reviewed_cs_us_pairs.json"):
        assert (Path("src/classical_conditioning") / file).read_text(
            encoding="utf-8"
        ) == (c / Path(file).name).read_text(encoding="utf-8")
    ledger = c / "window-outcomes.parquet"
    assert h(ledger) == j(c / "manifest.json")["files"][ledger.name]
    w = pd.read_parquet(ledger)
    key = ["fish_id", "assay", "group"]
    require_memberships(w.loc[w.figure2])
    for margin in [100, 0]:
        rows = w[w.figure2 & w.margin_ms.eq(margin)]
        assert (
            set(rows.acquisition_cs) == set(range(5, 95))
            and not rows.duplicated(key[:2] + ["acquisition_cs"]).any()
        )
        pd.testing.assert_series_equal(
            rows.groupby(key).size(), roster.groupby(key).size() * 90
        )
        eq(
            rows.response_log_median - rows.baseline_log_median,
            rows.response_minus_baseline_log_median,
        )
        selected = rows[
            rows.acquisition_cs.isin([*range(10, 15), *range(65, 70), *range(90, 95)])
        ]
        assert (
            selected.baseline_unrelated_us_ids.eq("").all()
            and selected.response_unrelated_us_ids.eq("").all()
        )
    return w, expected


def compute(w, i, margin):
    from scripts.paper.figure_02.population import require_trials

    sub = w.loc[w.figure2 & w.margin_ms.eq(margin) & w.assay.eq(assays[i])].copy()
    require_trials(sub, assays[i], margin)
    sub["condition_id"] = np.where(
        sub.group == "Control", "control", "delay" if not i else "trace"
    )
    sub["trial_number"] = sub.acquisition_cs
    sub["legacy_log_median_difference"] = sub.response_minus_baseline_log_median
    block = blocks(sub)
    test, changes = separate_tests("DEF"[i], block)
    return block, test, changes


from copy import deepcopy
import re


def nums(s):
    return np.array([float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s)])


def dots(g):
    return np.array(
        [(float(i.get("x")), float(i.get("y"))) for i in g.findall(".//{*}use")]
    )


def records(df, condition):
    return (
        df[df.Eligible & df.condition_id.eq(condition)]
        .pivot(index="fish_id", columns="Selected block order", values=VALUE)
        .reindex(columns=[0, 1, 2])
    )


def stars(t):
    return {
        (row.family, row.condition, row.left, row.right): row.stars
        for row in t.itertuples()
        if row.stars != "ns" and row.family != "change"
    }


def text_marks(doc, key):
    return [
        n
        for tag in ["plot", "comparisons"]
        for n in doc.find(f".//*[@id='block-{tag}-{key}']").findall(".//{*}text")
        if "*" in str(n.text)
    ]


def plot(doc, i, before, after, tests):
    # The selected template fixes all six columns. Fail if a contribution or overflow changes.
    key = "def"[i]
    g = doc.find(f".//*[@id='block-plot-{key}']")
    strip = doc.find(f".//*[@id='block-comparisons-{key}']")
    axes = [n for n in g if n.get("id", "").startswith("matplotlib.axis")]
    xs = np.array([float(q.get("x")) for q in axes[0].findall(".//{*}text")])
    top, bottom = sorted(nums(g[0][0].get("d"))[[1, 5]])
    y = lambda v: (top + bottom) / 2 - (bottom - top) * v / 0.8
    data = [n for n in g if n.get("id", "").startswith(("line2d_", "LineCollection_"))][
        1:
    ]

    def update(n, x, old_y, new_y):
        xy = dots(n)
        mask = np.isfinite(old_y)
        eq(xy, np.c_[x[mask], old_y[mask]], 2e-6)
        for point, value in zip(n.findall(".//{*}use"), new_y[mask], strict=True):
            point.set("y", f"{value:.6f}")
        path = n.find("{*}path")
        if path is not None:
            eq(nums(path.get("d")).reshape(-1, 2), xy, 2e-6)
            path.set(
                "d",
                " ".join(
                    ("L" if j and mask[j - 1] else "M") + f" {x[j]:.6f} {new_y[j]:.6f}"
                    for j in np.flatnonzero(mask)
                ),
            )
        eq(dots(n), np.c_[x[mask], new_y[mask]], 2e-6)

    offset = 0
    for l, condition in enumerate(["control", "delay" if not i else "trace"]):
        pre, post = [records(df, condition) for df in [before, after]]
        assert pre.index.equals(post.index) and pre.isna().equals(post.isna())
        for direction in [-1, 1]:
            assert (
                (direction * pre > 0.4).sum() == (direction * post > 0.4).sum()
            ).all()
        x = xs[3 * l : 3 * l + 3]
        for fish in pre.index:
            n = data[offset]
            offset += 1
            update(n, x, y(pre.loc[fish].values), y(post.loc[fish].values))
            n.set("data-acquisition", fish)
        lo, mid, hi = [y(q) for q in np.nanpercentile(pre, [25, 50, 75], axis=0)]
        u, m, v = [y(q) for q in np.nanpercentile(post, [25, 50, 75], axis=0)]
        for j, bar in enumerate(data[-8 + l * 3]):
            eq(nums(bar.get("d")), [x[j], lo[j], x[j], hi[j]], 2e-6)
            bar.set("d", f"M {x[j]:.6f} {u[j]:.6f} L {x[j]:.6f} {v[j]:.6f}")
        update(data[-7 + l * 3], x, lo, u)
        update(data[-6 + l * 3], x, hi, v)
        update(data[-2 + l], x, mid, m)
    assert offset == len(data) - 8
    # Bind each annotation by its actual comparison, using the frozen row geometry.
    marks = stars(tests)

    def take(family, condition, left, right):
        return marks.pop((family, condition, left, right))

    for n in list(g):
        if not n.get("id", "").startswith("text_") or not n[0].text.startswith("†"):
            continue
        j = np.argmin(abs(xs - float(n[0].get("x"))))
        cmp = ("zero", "control" if j < 3 else condition, j % 3, j % 3)
        if cmp in marks:
            n[0].text = "†" + marks.pop(cmp)
        else:
            g.remove(n)
    labels = [
        n for n in strip if n.get("id", "").startswith("text_") and "*" in n[0].text
    ]
    if i < 2:
        labels[0][0].text = take("within", condition, 0, 1)
        if not i:
            bracket = deepcopy(strip[0])
            label = deepcopy(labels[0])
            bracket.set("id", "delay-et-lt-bracket")
            label.set("id", "delay-et-lt-stars")
            dx = xs[5] - xs[4]
            # Same bracket separation as E in the as-assembled presentation.
            e = doc.find(".//*[@id='block-comparisons-e']")
            dy = nums(e[1][0].get("d"))[1] - nums(e[0][0].get("d"))[1]
            for n in (bracket, label):
                n.set("transform", f"translate({dx:.6f} {dy:.6f})")
            label[0].text = take("within", condition, 1, 2)
            strip.append(bracket)
            strip.append(label)
        else:
            labels[1][0].text = take("within", condition, 1, 2)
    labels[-1][0].text = take("between", condition + " vs control", 1, 1)
    assert not marks
    assert sorted(n.text.replace("†", "") for n in text_marks(doc, key)) == sorted(
        stars(tests).values()
    )


def produce(ledger):
    from scripts.paper.figure_02.population import require_trials

    for margin in (0, 100):
        require_trials(ledger.loc[ledger.figure2 & ledger.margin_ms.eq(margin)], margin=margin)
    doc = ET.parse(fr)
    tables = {}
    for i, k in enumerate(dirs):
        before = pd.read_csv(a / k / "fish-blocks.csv", float_precision="round_trip")
        for margin in [100, 0]:
            after, t, changes = compute(ledger, i, margin)
            assert t.p_holm18.notna().all() and len(t) == 18
            assert after[["condition_id", "fish_id", "Selected block order"]].equals(
                before[["condition_id", "fish_id", "Selected block order"]]
            )
            if margin == 100:
                plot(doc, i, before, after, t)
            print(
                k,
                margin,
                after.Eligible.sum(),
                (after.Eligible & ((after[VALUE] - before[VALUE]).abs() > 1e-12)).sum(),
            )
            display = after.rename(columns={VALUE: "median_delta_ln_vigor"}).assign(
                previous_fixed_value=before[VALUE], previous_eligible=before.Eligible
            )
            for label, frame in [
                ("blocks", display),
                ("holm18", t),
                ("changes", changes),
            ]:
                tables.setdefault(label, []).append(
                    frame.assign(assay=assays[i], margin_ms=margin)
                )
    return doc, {k: pd.concat(parts, ignore_index=True) for k, parts in tables.items()}


CAPTION = """# Figure 2 | Population responses during Delay and Trace conditioning

Review candidate, 27 December 2026. The observational roster contains 35 Control and 40 Delay fish, 76 Control and 116 fixed 3 s Trace fish, and 25 Control and 22 fixed 10 s Trace fish. The 25 shared Trace controls contribute once to each assay, with separate windows. The 289 acquisitions include 35 partially reinforced 3 s Trace fish. The corrected Delay recording 20221118_01 has partial clock support during priming. All displayed cue onsets are supported. Whole-fish adjudication remains open.

**a–c** Each one-second bin summarizes the natural log of positive within-bout angular speed (rad/ms) by its median. For each fish and trial, subtract the median of finite baseline bins over [−15, 0) s. Average these differences across contributing fish, centre each pooled row on its baseline median and divide by its baseline median absolute deviation / 0.6744897501960817. Colour saturates at ±2 robust z units. Black indicates an undefined value. Green guides indicate cue onset and nominal offset. Violet indicates expected US onset in training. Actual pairing varies. White lines separate phases. Display trials 1–90 correspond to acquisition CS5–94.

**d–i** Using the reconstructed capture clock, 700 Hz grid, 40 Hz Butterworth bout detector and seven-sample cubic Savitzky–Golay within-bout vigor, subtract the baseline median log positive angular speed from its response median. Relative to logged cue onset, use [−15, −0.10) s and [+0.10, E−0.10) s. E is the logged paired US onset, or 9, 13 or 20 s for catches and unpaired trials in the respective assays. A window without positive vigor leaves the difference undefined. The separate zero-margin check uses [−15, 0) and [0, E). Arithmetic mean ratios, including finite zero speeds, are retained separately in the [event ledger](<../../../../../../../Processed Data/paper-behavioral-reanalysis/cs-us-event-windows-20261207-v1/window-outcomes.parquet>).

**d–f** Points show each fish’s median difference for acquisition CS10–14 (PT), 65–69 (ET) and 90–94 (LT), requiring at least three defined trials per block. No unrelated US overlapped these windows. Thin lines connect repeated observations. Black points and whiskers show the median and interquartile range. Triangles mark observations beyond ±0.40, with counts for multiple fish. Tests use the full values. Daggers indicate exact two-sided sign tests against zero. Coloured brackets use paired sign tests on within-fish changes. Black brackets compare groups with two-sided Brunner–Munzel tests using t calibration. Each panel’s Holm family includes all 18 tests, including three between-group comparisons of paired changes reported only in the [table](<../../../../../../../Processed Data/paper-behavioral-reanalysis/figure-02-main-pipeline-20261227-v01/holm18.csv>). One to four stars indicate adjusted p below 0.05, 0.01, 0.001 and 0.0001, respectively.

**g–i** Upper curves show observed across-fish medians with pointwise 95% intervals from 5,000 within-group whole-fish resamples, using defined estimates. Of the defined Control trials, 205/2,342, 630/6,101 and 282/1,994 include an unrelated US in at least one measurement window. These trials remain in the analysis and may include shock responses. No prior-US filter was applied.

Lower curves show the Control minus conditioned gap in response log vigor from a phase-aware Gaussian mixed model at a common pre-cue baseline. Smoothed marks identify gaps whose nominal simultaneous 95% band excludes zero. Unsmoothed marks use the gap between means of observed within-fish log differences. Within each assay and method the band covers 90 gaps and 90 changes from the average Pre gap. All axes use ±0.30 log units. Numbering restarts within each phase. The smoothed gap band excludes zero from Train 9 through Test 5 in g and Train 6 through Test 8 in h, and nowhere in i. Each model required an optimizer retry. All three yielded 999 successful bootstrap refits out of 999. Heavy-tailed residuals and changing measurement availability limit interpretation. These exploratory intervals do not establish learning onset or extinction.
"""


def main():
    import argparse
    from datetime import datetime, timezone

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save",
        action="store_true",
        help="Create the isolated numerical and review bundles once",
    )
    args = parser.parse_args()
    ledger, expected = authenticate()
    for prefix, uri in ET.iterparse(fr, events=["start-ns"]):
        ET.register_namespace(*uri)
    doc, tables = produce(ledger)
    svg = ET.tostring(doc.getroot(), encoding="utf-8", xml_declaration=True)
    check = ET.fromstring(svg)
    ids = [n.get("id") for n in check.iter() if n.get("id")]
    assert len(ids) == len(set(ids))
    for n in check.iter():
        ref = n.get("{http://www.w3.org/1999/xlink}href", "")
        if ref.startswith("#"):
            assert ref[1:] in ids
    for key in "def":
        for name in ["plot", "comparisons"]:
            ident = f"block-{name}-{key}"
            check.find(f".//*[@id='{ident}']").clear()
    prior = ET.parse(fr).getroot()
    for key in "def":
        for name in ["plot", "comparisons"]:
            prior.find(f".//*[@id='block-{name}-{key}']").clear()
    assert ET.tostring(prior) == ET.tostring(check)
    if not args.save:
        return
    if out.exists() or d2.exists():
        raise FileExistsError("Review already exists")
    for path, sha in expected.items():
        assert h(path) == sha
    out.mkdir()
    for label, table in tables.items():
        file = out / (label + ".csv")
        table.to_csv(file, index=False)
        pd.testing.assert_frame_equal(
            pd.read_csv(file, float_precision="round_trip"), table, check_dtype=False
        )
    files = [
        Path(__file__).resolve(),
        Path("uv.lock"),
        Path("scripts/paper/figure_02/trace10/trace10_panel_statistics.py"),
        Path("src/classical_conditioning/analysis/bout_block_statistics.py"),
        Path("src/classical_conditioning/analysis/cs_us_windows.py"),
        Path("src/classical_conditioning/config/reviewed_cs_us_pairs.json"),
    ]
    import scipy, statsmodels

    receipt = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        command=sys.orig_argv,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        python=sys.version,
        versions=dict(
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            statsmodels=statsmodels.__version__,
        ),
        inputs={str(x): s for x, s in expected.items()},
        code={str(x.resolve()): h(x) for x in files},
        ledger_sha256=h(c / "window-outcomes.parquet"),
        scope="Figure 2 D–F. figure2=true, 100 ms primary, 0 ms sensitivity. No unrelated US overlaps in selected blocks. No new fish processing or model fits.",
        method="Median trial delta log vigor, PT10–14 ET65–69 LT90–94. Eligible at >=3 per block. Six exact zero, six paired exact sign, three Brunner–Munzel levels and three Brunner–Munzel paired changes, Holm18 per panel and margin. Changes use later minus earlier.",
        files={x.name: h(x) for x in out.glob("*.csv")},
    )
    (out / "manifest.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    d2.mkdir()
    (d2 / (stem + ".svg")).write_bytes(svg)
    (d2 / (stem + "-legend.md")).write_text(CAPTION, encoding="utf-8")


if __name__ == "__main__":
    main()

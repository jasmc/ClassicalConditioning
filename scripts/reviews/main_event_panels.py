"""Read-only checks of the 27 December Figure 2 and Figure 3 main review.

Use python -B -m scripts.reviews.main_event_panels from Analysis. Compares
the saved products with the shared event ledger, source bins, resamples
and selected artwork. Does not fit a model or adjudicate an acquisition.
"""

import base64
import io
import re
import warnings
from xml.etree import ElementTree as ET

import matplotlib as mpl
import numpy as np
import pandas as pd
from PIL import Image

from scripts.paper.figure_02.assembly.review_main_windows import (
    a,
    assays,
    authenticate,
    c,
    d2,
    dirs,
    dots,
    eq,
    f,
    fr,
    h,
    j,
    nums,
    out,
    p,
    produce,
    stem,
    v,
)
from scripts.paper.figure_03.render_delay_scores import example_fish

old = v / "figure-02-presentation-289-20261206-v2"
b = f / "figure-03/assembly/versions/figure3-delay-expression-cs-us-20261207-v1"
ft = (
    f
    / "figure-03/frozen/figure-03-delay-expression-cs-us-20261216-v01/figure-03-delay-expression-cs-us-20261216-v01.svg"
)
dec19 = (
    f
    / "figure-03/assembly/versions/figure-03-delay-expression-cs-us-20261219-v01/figure-03-delay-expression-cs-us-20261219-v01.svg"
)


def check_inputs():
    w, _ = authenticate()
    assert (
        h(old / "version-lock.json")
        == j(c / "window-inputs.json")["parent_lock_sha256"]
    )
    assert (
        h(old / "fish-bins.parquet")
        == j(old / "version-lock.json")["files_relative_to_package"][
            "fish-bins.parquet"
        ]["sha256"]
    )
    assert (
        h(out / "manifest.json")
        == "efea176090bf7277e522e03cb6d5d90df8ee2980462a7211539e90766c8eb2f4"
    )
    for name, digest in j(out / "manifest.json")["files"].items():
        assert h(out / name) == digest, name
    assert h(ft) == "54724bb22d884bef06d62e7d99c3acf7a9dff6f265276c886b51eaac935e09e5"
    assert (
        h(dec19) == "8e47d15566052843621b868708e3e1a4cccda63ea3b7ff93c24afb879049a70d"
    )
    assert (
        h(b / "preview.json")
        == "ceb276c8a86e2aa8b407ac28f81294aeed9ad4768de9091beed3c7a4bbba72b8"
    )
    for item in j(b / "preview.json")["artifacts"]:
        assert h(b / item["path"]) == item["sha256"], item["path"]
    assert (
        h(c / "window-outcomes.parquet")
        == j(b / "input-provenance.json")["canonical_trial_ledger"]["sha256"]
    )
    return w


def review_blocks(w):
    for _, binding in ET.iterparse(fr, events=["start-ns"]):
        ET.register_namespace(*binding)
    doc, frames = produce(w)
    for label, table in frames.items():
        pd.testing.assert_frame_equal(
            pd.read_csv(out / (label + ".csv"), float_precision="round_trip"),
            table,
            check_dtype=False,
        )
    # Display-only correction after the first proof. Neither dagger may obscure an overflow count.
    g = doc.find(".//*[@id='block-plot-e']")
    marks = [n for n in g if n.find("{*}text") is not None and n[0].text == "†*"]
    assert len(marks) == 2
    for n in marks:
        n.set("transform", "translate(0 34.0)")
    assert (
        ET.tostring(doc.getroot(), encoding="utf-8", xml_declaration=True)
        == (d2 / (stem + ".svg")).read_bytes()
    )


def review_intervals(w):
    for assay, folder in zip(assays, dirs, strict=True):
        group = w[w.figure2 & w.margin_ms.eq(100) & w.assay.eq(assay)]
        trials = pd.read_csv(a / folder / "trial-contrasts.csv")
        points = pd.read_csv(a / folder / "observed-trajectory.csv")
        rng = np.random.default_rng(10)
        values = {}
        for arm, key in [(assay, "delay"), ("Control", "control")]:
            arr = (
                group[group.group.eq(arm)]
                .pivot(
                    index="fish_id",
                    columns="acquisition_cs",
                    values="response_minus_baseline_log_median",
                )
                .sort_index()
                .to_numpy()
            )
            values[key] = arr
            observed = points[points.group.eq(key)].sort_values("acquisition_cs")
            eq(observed.acquisition_cs, np.arange(5, 95))
            eq(observed["median"], np.nanmedian(arr, axis=0))
            eq(observed.contributing_fish, np.isfinite(arr).sum(axis=0))
            idx = rng.integers(len(arr), size=(5000, len(arr)))
            for col, row in enumerate(observed.itertuples()):
                samples = arr[:, col][idx]
                ok = np.isfinite(samples).any(axis=1)
                assert ok.sum() == row.defined_draws
                eq(
                    np.percentile(np.nanmedian(samples[ok], axis=1), [2.5, 97.5]),
                    [row.lower, row.upper],
                )
        eq(
            trials.unsmoothed_gap_estimate,
            np.nanmean(values["control"], axis=0) - np.nanmean(values["delay"], axis=0),
        )
        fit = j(a / folder / "trial-fit.json")
        assert fit["model_refits_attempted"] == fit["model_refits_succeeded"] == 999
        with np.load(a / folder / "contrast-bootstrap-draws.npz") as draws:
            for method in ["mixed", "unsmoothed"]:
                gaps = trials[method + "_gap_estimate"].to_numpy()
                estimates = np.r_[gaps, gaps - gaps[:10].mean()]
                boot = draws[method]
                complete = boot[np.isfinite(boot).all(axis=1)]
                assert len(complete) == fit[method]["complete_draws"] >= 950
                scale = complete.std(axis=0, ddof=1)
                critical = np.quantile(
                    np.max(np.abs((complete - estimates) / scale), axis=1), 0.95
                )
                eq(critical, fit[method]["critical_value"])
                for label, result in [
                    ("estimate", estimates),
                    ("lower", estimates - critical * scale),
                    ("upper", estimates + critical * scale),
                    ("marked", np.abs(estimates) > critical * scale),
                ]:
                    eq(
                        np.concatenate(
                            [
                                trials[f"{method}_{effect}_{label}"]
                                for effect in ["gap", "change"]
                            ]
                        ),
                        result,
                    )
        print(assay, "intervals and marks matched")


def zscore(z):
    ref = z[:, 5:20]
    med = np.nanmedian(ref, axis=1)[:, None]
    mad = np.nanmedian(abs(ref - med), axis=1)[:, None] / 0.6744897501960817
    return (z - med) / np.where(mad > 0, mad, np.nan)


def raster(path, tag, raw):
    g = ET.parse(path).find(".//*[@id='%s']" % tag)
    im = g.find(".//{*}image")
    arr = np.array(
        Image.open(
            io.BytesIO(
                base64.b64decode(
                    im.get("{http://www.w3.org/1999/xlink}href").split(",")[1]
                )
            )
        ).convert("RGB")
    )
    cmap = mpl.colormaps["managua_r"].copy()
    cmap.set_bad("black")
    target = cmap(np.clip((raw + 2) / 4, 0, 1), bytes=True)[:, :, :3]
    rows, cols = arr.shape[:2]
    sampled = arr[
        ((np.arange(90) + 0.5) * rows / 90).astype(int)[:, None],
        ((np.arange(40) + 0.5) * cols / 40).astype(int),
    ]
    assert np.array_equal(sampled[::-1], target), tag


def review2():
    ro = pd.read_csv(a / "roster.csv")
    bins = pd.read_parquet(old / "fish-bins.parquet").sort_values(
        ["fish_id", "acquisition_cs", "bin_start_ms"]
    )
    z = bins.bin_log_vigor.values.reshape(-1, 40)
    eq((z - np.nanmedian(z[:, 5:20], axis=1)[:, None]).flatten(), bins.delta_log_vigor)
    for i, k in enumerate(dirs):
        cells = pd.read_csv(a / k / "heatmap-cells.csv")
        for l, group in enumerate(["Control", assays[i]]):
            ids = ro.loc[(ro.assay == assays[i]) & (ro.group == group), "fish_id"]
            table = (
                bins[bins.fish_id.isin(ids)]
                .groupby(["acquisition_cs", "bin_start_ms"])
                .delta_log_vigor
            )
            df = cells[cells.condition_id == group]
            eq(table.count(), df.contributing_fish)
            eq(table.mean(), df.mean_delta_log_vigor)
            mat = zscore(table.mean().values.reshape(90, 40))
            eq(mat.flatten(), df.robust_z)
            raster(fr, f"heatmap-{i}-{l}", mat)


def review3(w):
    t = pd.read_parquet(b / "trials.parquet").sort_values(["fish", "trial"])
    fish = pd.read_csv(b / "fish.csv", float_precision="round_trip").sort_values("fish")
    print(
        "scores",
        fish.groupby("condition")[["score", "movement_score"]].agg(["count", "median"]),
    )
    for m in [100, 0]:
        q = (
            w[w.figure3 & w.margin_ms.eq(m)]
            .sort_values(["fish_id", "acquisition_cs"])
            .reset_index(drop=True)
        )
        assert list(zip(q.fish_id, q.acquisition_cs)) == list(zip(t.fish, t.trial))
        mask = q.baseline_unrelated_us_ids.ne("") | q.response_unrelated_us_ids.ne("")
        eq(mask, t[f"shock_overlap_{m}ms"])
        move = 100 * (
            q.response_moving_samples / q.response_detector_valid_samples
            - q.baseline_moving_samples / q.baseline_detector_valid_samples
        )
        print("mask", m, mask[q.acquisition_cs.between(40, 64)].sum())
        for label, series, field in [
            (
                "log_difference",
                q.response_log_median - q.baseline_log_median,
                "score" if m else "log_zero_margin_score",
            ),
            (
                "movement_difference",
                move,
                "movement_score" if m else "movement_zero_margin_score",
            ),
            (
                "arithmetic_ratio",
                q.arithmetic_ratio,
                "ratio_score" if m else "ratio_zero_margin_score",
            ),
        ]:
            series = series.mask(mask)
            eq(series, t[f"{label}_screened_{m}ms"])

            def epoch(lo, hi):
                return (
                    series[q.acquisition_cs.between(lo, hi)].groupby(q.fish_id).median()
                )

            eq(epoch(5, 14) - epoch(40, 64), fish[field])
    bins = pd.read_parquet(b / "bins.parquet").sort_values(
        ["fish", "trial", "bin_start_s"]
    )
    eq(zscore(bins.bin_log_vigor.values.reshape(-1, 40)).flatten(), bins.robust_z)
    assert example_fish(fish) == j(b / "input-provenance.json")["illustrative_fish"]
    for i, x in enumerate(example_fish(fish)):
        for path in [ft, dec19]:
            raster(
                path,
                f"axes_{3+2*i}",
                bins[bins.fish == x].robust_z.values.reshape(90, 40),
            )


def dots3(path):
    doc = ET.parse(path)
    get = lambda key: doc.find(".//*[@id='%s']" % key)
    t = pd.read_parquet(b / "trials.parquet").sort_values(["fish", "trial"])
    fish = pd.read_csv(b / "fish.csv", float_precision="round_trip").sort_values("fish")
    for i, field in enumerate(["score", "movement_score"]):
        g = get(f"axes_{i+1}")
        ticks = [
            (float(q.text.replace("−", "-")), float(q.get("x")))
            for q in g.findall(".//{*}text")
            if re.fullmatch("−?[0-9.]+", q.text or "")
        ]
        k, offset = np.polyfit(*np.array(ticks).T, 1)
        for l, group in enumerate(["Control", "Delay"]):
            s = fish[fish.condition == group][field].dropna()
            eq(dots(get(f"PathCollection_{i*2+l+1}"))[:, 0], offset + k * s, 2e-5)
            bars = [n for n in g if n.get("id", "").startswith("line2d_")][-2:]
            eq(nums(bars[l][0].get("d"))[::2], offset + k * s.median(), 2e-5)
    examples = example_fish(fish)
    limit = 1.04 * t[t.fish.isin(examples)].primary_outcome.abs().max()
    for i, fish_id in enumerate(examples):
        z = t[t.fish == fish_id].dropna(subset=["primary_outcome"])
        g = get(f"axes_{4+2*i}")
        left, bottom, right, _, _, top = nums(g[0][0].get("d"))[:6]
        xx = lambda x: left + (right - left) * (x - 4) / 91
        yy = lambda y: (top + bottom) / 2 - y * (bottom - top) / (2 * limit)
        eq(
            dots(get(f"PathCollection_{i+5}")),
            np.c_[xx(z.trial), yy(z.primary_outcome)],
            2e-5,
        )
        for l, (lo, hi) in enumerate([(5, 14), (40, 64)]):
            y = yy(z[z.trial.between(lo, hi)].primary_outcome.median())
            eq(nums(g[-2 + l][0].get("d")), [xx(lo), y, xx(hi), y], 2e-5)
    print(path.name, "all points, bars verified")


def main():
    w = check_inputs()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="All-NaN slice encountered", category=RuntimeWarning
        )
        review2()
        review_blocks(w)
        review_intervals(w)
        review3(w)
        dots3(ft)
        dots3(dec19)
    print(
        "Saved product checks passed. Scientific review and author decisions are separate."
    )


if __name__ == "__main__":
    main()

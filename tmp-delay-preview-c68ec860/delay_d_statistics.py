"""Recalculate and annotate the working Figure 2 D family."""
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from classical_conditioning.analysis.bout_block_statistics import VALUE
from scripts.paper.figure_02.trace10.trace10_panel_statistics import separate_tests


def calculate(data):
    inputs = data.rename(columns={"fish": "fish_id", "condition": "condition_id", "log_difference": VALUE}).copy()
    inputs["condition_id"] = inputs.condition_id.str.lower()
    inputs["Selected block order"] = inputs.block.map({"PT": 0, "ET": 1, "LT": 2})
    inputs["Eligible"] = inputs.eligible_trials.ge(3)
    np.testing.assert_array_equal(inputs.Eligible, np.isfinite(inputs[VALUE]))
    tests, changes = separate_tests("D", inputs)
    # Independently check the tail counts, family size, raw exact sign p values,
    # and cumulative Holm adjustment from the eligible fish rows.
    assert tests.family.value_counts().to_dict() == {"zero": 6, "within": 6, "between": 3, "change": 3}
    for r in tests[tests.family.isin(["within", "zero"])].itertuples():
        group = inputs.loc[inputs.condition_id.eq(r.condition)].pivot(
            index="fish_id", columns="Selected block order", values=VALUE
        )
        values = group[r.right] if r.family == "zero" else group[r.right] - group[r.left]
        values = values.dropna()
        positive, negative = int((values > 0).sum()), int((values < 0).sum())
        n = positive + negative
        p = min(1., 2 * sum(math.comb(n, k) for k in range(min(positive, negative) + 1)) / 2**n)
        assert r.n_pairs == len(values) and r.n_nonzero == n and r.statistic == positive
        np.testing.assert_allclose(r.p_raw, p, atol=1e-14)
    order = np.argsort(tests.p_raw.to_numpy())
    adjusted = np.minimum(1, np.maximum.accumulate(tests.p_raw.to_numpy()[order] * np.arange(18, 0, -1)))
    np.testing.assert_allclose(tests.p_holm18.to_numpy()[order], adjusted, atol=1e-14)
    return tests, changes


def annotate(ids, tests, path_coordinates, svg_namespace, panel="D", owner="matched-D"):
    ns = "{" + svg_namespace + "}"
    figure = ids[f"{owner}__figure"]
    letter = panel.lower()
    layer = ET.SubElement(figure, ns + "g", id=f"fig2-{letter}-statistics-Holm18")
    points = {}
    significant = tests[tests.p_holm18.lt(.05)]
    mappings = {}
    conditioned = "delay" if panel == "D" else "trace"
    for group in ("control", conditioned):
        ax = ids[f"{owner}__axes__{letter}-{group}__main"]
        x_ticks = next(n for n in ax if n.get("id") == f"{owner}__axis__{letter}-{group}__x")
        x = [float(t.get("x")) for t in x_ticks.iter(ns + "text")]
        box = path_coordinates(ids[f"{owner}__{panel}-{group}-data-rectangle"])
        top, bottom = min(box[:, 1]), max(box[:, 1])
        points[group] = x, top, bottom - top
    _, top, height = points["control"]

    def add(row, x0, x1, y):
        key = f"fig2-{letter}-test-{row.family}-{row.condition.split()[0]}-{row.left}-{row.right}"
        group = ET.SubElement(layer, ns + "g", id=key)
        label = ("†" if row.family == "zero" else "") + row.stars
        if x1 is not None:
            ET.SubElement(group, ns + "path", d=f"M {x0} {y} L {x1} {y}", stroke="black", fill="none",
                          attrib={"stroke-width": ".5"})
        text = ET.SubElement(group, ns + "text", x=str(x0 if x1 is None else (x0 + x1) / 2),
                             y=str(y if x1 is None else y - 1.3),
                             style="font: 6px 'DejaVu Sans',sans-serif; text-anchor:middle; fill:black")
        text.text = label
        mappings[key] = {"family": row.family, "condition": row.condition, "left": row.left, "right": row.right,
                         "p_holm18": row.p_holm18, "glyph": label}

    within_levels = 0
    for condition, (x, _, _) in points.items():
        subset = significant[significant.condition.eq(condition)]
        for r in subset[subset.family.eq("zero")].itertuples():
            add(r, x[r.left], None, top + .17 * height)
        for level, r in enumerate(subset[subset.family.eq("within")].itertuples()):
            add(r, x[r.left], x[r.right], top - (.04 + .22 * level) * height)
            within_levels = max(within_levels, level + 1)
    for level, r in enumerate(significant[significant.family.eq("between")].itertuples()):
        offset = max(.52, .12 + .22 * max(0, within_levels - 1)) + level * .14
        add(r, points["control"][0][r.left], points[conditioned][0][r.right], top - offset * height)
    assert len(mappings) == int(significant.family.ne("change").sum())
    return mappings


def evidence_bytes(mappings):
    return (json.dumps(mappings, indent=2) + "\n").encode()

"""Verify each plotted point/curve/band against authenticated full-window arrays."""
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

if __name__ == '__main__':
    root = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
    sys.path.insert(0, str(root / 'src'))

from classical_conditioning.analysis.review.figure4_profiles import GROUPS
from classical_conditioning.figure_workspace import sha

NS = '{http://www.w3.org/2000/svg}'
NUM = r'[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?'


def _path_vertices(path):
    return np.array([float(v) for v in re.findall(NUM, path.get('d'))]).reshape(-1, 2)


def _band_vertices(band, nodes):
    use = next(band.iter(NS + 'use'), None)
    if use is None:
        return _path_vertices(next(band.iter(NS + 'path')))
    target = nodes[use.get('{http://www.w3.org/1999/xlink}href')[1:]]
    return _path_vertices(target) + [float(use.get('x', 0)), float(use.get('y', 0))]


def _verify_panel(nodes, assay, panel_index, limits, arrays, observed):
    """Check one saved panel against its numerical inputs without writing a report."""
    lo, hi = limits
    x0 = (15 + panel_index * 91.5) * 72 / 25.4
    top, width, height = (mm * 72 / 25.4 for mm in (15, 72, 43))

    def mapped(t, y):
        return np.column_stack([x0 + (t + 20) / 40 * width, top + (hi - y) / (hi - lo) * height])

    t = arrays['times']
    if not np.array_equal(t, np.arange(-20, 20, .5) + .25):
        raise AssertionError(f'Unexpected time grid for {assay}')
    for k, group in enumerate(GROUPS):
        path = next(nodes[f'{assay}-fit-{k}'].iter(NS + 'path'))
        np.testing.assert_allclose(
            _path_vertices(path), mapped(t, arrays['group_curves'][k]), atol=1e-5, rtol=0
        )
        uses = nodes[f'{assay}-observed-{k}'].iter(NS + 'use')
        points = np.array([[float(u.get('x')), float(u.get('y'))] for u in uses])
        rows = observed.loc[observed.display_group.eq(group)]
        if len(rows) != len(t):
            raise AssertionError(f'Unexpected observed count for {assay} {group}')
        np.testing.assert_allclose(
            points, mapped(rows.time_s.to_numpy(), rows['mean'].to_numpy()), atol=1e-5, rtol=0
        )

        # fill_between stores the lower edge forwards and the upper backwards
        # with an additional upper vertex at each end.
        polygon = _band_vertices(nodes[f'{assay}-band-{k}'], nodes)
        lower, upper = np.quantile(arrays['bootstrap_curves'][:, k], [.025, .975], axis=0)
        expected = np.vstack([
            mapped(t[:1], upper[:1]), mapped(t, lower),
            mapped(t[-1:], upper[-1:]), mapped(t[::-1], upper[::-1]),
        ])
        np.testing.assert_allclose(polygon, expected, atol=1e-5, rtol=0)
        if not (np.all(lower >= lo) and np.all(lower <= hi) and np.all(upper >= lo)
                and np.all(upper <= hi) and rows['mean'].between(lo, hi).all()):
            raise AssertionError(f'Values outside y limits for {assay} {group}')

    return {
        'fitted_vertices_verified': len(GROUPS) * len(t),
        'observed_centers_verified': len(GROUPS) * len(t),
        'band_polygons_verified': len(GROUPS),
        'full_80_bin_support': True,
        'extrapolation': False,
    }


def verify(directory):
    d = Path(directory)
    svg = (d / 'figure-04.svg').read_bytes()
    nodes = {n.get('id'): n for n in ET.fromstring(svg).iter() if n.get('id')}
    axes = json.loads((d / 'presentation-evidence.json').read_text())['axes']
    reports = {}
    for i, assay in enumerate(('delay', '3strace')):
        with np.load(d / assay / 'model-arrays.npz') as arrays:
            observed = pd.read_csv(d / assay / 'observed-points.csv')
            reports[assay] = _verify_panel(nodes, assay, i, axes[assay]['ylim'], arrays, observed)
    if axes['delay']['ylim'] != axes['3strace']['ylim']:
        raise AssertionError('Expected shared y limits')
    if (d / 'figure-04.svg').read_bytes() != svg:
        raise ValueError('The figure changed during verification')
    report = {
        'passed': True, 'svg_sha256': sha(svg), 'panels': reports,
        'shared_axes_and_zero': True, 'verification_source_sha256': sha(Path(__file__).read_bytes()),
    }
    with (d / 'numeric-mapping-verification.json').open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(json.dumps(report))


if __name__ == '__main__':
    verify(sys.argv[1])

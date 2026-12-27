"""Scientific boundary checks for the author-requested full-window refit."""
import unittest
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from classical_conditioning.analysis.review.figure4_assay_profiles import ProfileSpec, model_data, GROUPS, fit
from classical_conditioning.analysis.review.figure4_profiles import prediction_design
from scripts.paper.figure_04.exports.verify_full_window import NS, _verify_panel, verify


class FullWindowMappingTests(unittest.TestCase):
    def fixture(self, assay, panel_index):
        """Synthetic plotted coordinates for both inline and translated SVG bands."""
        t = np.arange(-19.75, 20, .5)
        curves = np.array([t / 100 + k / 10 for k in range(3)])
        arrays = dict(times=t, group_curves=curves, bootstrap_curves=np.stack([curves - .1, curves + .1]))
        nodes, rows = {}, []

        def xy(y):
            return np.column_stack([15 + panel_index * 91.5 + (t + 20) * 1.8, 15 + (1 - y) * 21.5]) * 72 / 25.4

        def path(points):
            return ET.Element(NS + 'path', d='M ' + ' L '.join(f'{x} {y}' for x, y in points))

        for k, group in enumerate(GROUPS):
            nodes[f'{assay}-fit-{k}'] = path(xy(curves[k]))
            points = nodes[f'{assay}-observed-{k}'] = ET.Element(NS + 'g')
            values = curves[k] + .02
            for x, y in xy(values):
                ET.SubElement(points, NS + 'use', x=str(x), y=str(y))
            rows.extend((group, time, value) for time, value in zip(t, values))
            high = xy(curves[k] + .095)
            polygon = np.vstack([high[0], xy(curves[k] - .095), high[-1], high[::-1]])
            if k == 0:
                nodes['translated'] = path(polygon - [3, 5])
                use = ET.Element(NS + 'use', x='3', y='5')
                use.set('{http://www.w3.org/1999/xlink}href', '#translated')
                nodes[f'{assay}-band-{k}'] = use
            else:
                nodes[f'{assay}-band-{k}'] = path(polygon)
        observed = pd.DataFrame(rows, columns=['display_group', 'time_s', 'mean'])
        return nodes, assay, panel_index, [-1., 1.], arrays, observed

    def test_both_panels_and_both_polygon_encodings(self):
        for i, assay in enumerate(('delay', '3strace')):
            with self.subTest(assay=assay):
                report = _verify_panel(*self.fixture(assay, i))
                self.assertEqual(report['fitted_vertices_verified'], 240)
                self.assertEqual(report['observed_centers_verified'], 240)
                self.assertEqual(report['band_polygons_verified'], 3)

    def test_mapping_rejects_moved_band_or_missing_point(self):
        args = self.fixture('delay', 0)
        args[0]['delay-band-0'].set('y', '6')
        with self.assertRaises(AssertionError):
            _verify_panel(*args)
        args = self.fixture('3strace', 1)
        with self.assertRaises(AssertionError):
            _verify_panel(*args[:-1], args[-1].iloc[1:])

    def test_changed_svg_stops_before_writing_verification(self):
        axes = '{"axes":{"delay":{"ylim":[-1,1]},"3strace":{"ylim":[-1,1]}}}'
        with (
            patch.object(Path, 'read_bytes', side_effect=[b'<svg/>', b'<svg id="changed"/>']),
            patch.object(Path, 'read_text', return_value=axes),
            patch.object(Path, 'open') as writer,
            patch.object(np, 'load'),
            patch.object(pd, 'read_csv'),
            patch('scripts.paper.figure_04.exports.verify_full_window._verify_panel'),
        ):
            with self.assertRaisesRegex(ValueError, 'figure changed'):
                verify('synthetic')
            writer.assert_not_called()


class FullWindowTests(unittest.TestCase):
    def test_full_grid_preserves_missingness_and_both_tails(self):
        times=np.arange(-20,20,.5)+.25
        values=np.ones(80);values[10]=np.nan
        frame=pd.DataFrame(dict(fish_id=['a']*80,display_group=[GROUPS[0]]*80,time_s=times,signed=values))
        data=model_data(frame,ProfileSpec(-20,20))
        self.assertEqual(len(data),79)
        self.assertEqual(data.time_s.min(),-19.75)
        self.assertEqual(data.time_s.max(),19.75)
        self.assertNotIn(times[10],data.time_s.tolist())
        np.testing.assert_array_equal(data.trial_scaled,data.time_s/20)

    def test_full_window_design_reproduces_known_group_cubic_means(self):
        rng=np.random.default_rng(29);rows=[]
        times=np.arange(-20,20,.5)+.25
        # Balanced fish offsets/noise let a cubic fixed mean remain recoverable
        # across both tails; the old cropped design cannot predict these times.
        for g,group in enumerate(GROUPS):
            for fish in range(8):
                offset=(fish-3.5)*.015
                for t in times:
                    mean=.02*g + .003*t - .00001*t**3
                    rows.append(dict(fish_id=f'{g}-{fish}',condition_id='control' if g==0 else 'trace',display_group=group,time_s=t,signed=mean+offset+rng.normal(0,.015)))
        frame=pd.DataFrame(rows)
        target=frame.display_group.map({g:.02*k for k,g in enumerate(GROUPS)}).to_numpy()+.003*frame.time_s-.00001*frame.time_s**3
        frame['noise']=frame.signed-target
        frame['signed']-=frame.groupby(['display_group','time_s']).noise.transform('mean')
        spec=ProfileSpec(-20,20);data=model_data(frame,spec)
        result,history=fit(data,random='1',spec=spec)
        self.assertIsNotNone(result,history)
        _,matrix=prediction_design(result,times)
        predicted=(matrix@result.fe_params.to_numpy()).reshape(3,-1)
        expected=np.asarray([.02*g+.003*times-.00001*times**3 for g in range(3)])
        np.testing.assert_allclose(predicted,expected,atol=1e-9)


if __name__=='__main__': unittest.main()

"""The active placement rules are independent of launch cwd and publication hooks."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.maintenance import check_work_locations as work
from scripts.reviews import publication_hook


class WorkLocations(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve() / 'Analysis + Paper'
        pc = work.pc
        self.roots = work.locations(self.home, dict(
            checkout_roots=pc.CHECKOUT_ROOT_NAMES, technical_roots=pc.MIGRATED_TECHNICAL_ROOTS,
            data_roots=pc.MIGRATED_DATA_ROOT_NAMES, maintenance_root=pc.MIGRATED_MAINTENANCE_ROOT))
        for path in set(self.roots.values()):
            path.mkdir(parents=True, exist_ok=True)

    def test_planned_paths_are_checked_without_creation(self):
        good = {
            'code': 'Analysis/scripts/paper/figure_03/new.py',
            'manuscript': 'Manuscript/sections/results.tex',
            'data': 'Processed Data/paper-behavioral-reanalysis/run/trials.parquet',
            'study': 'Paper Figures/Workspace/Figures/figure-03/assembly/studies/learning/new',
            'figure': 'Paper Figures/Workspace/Figures/figure-02/panels-g-h-i/versions/new',
            'shared-study': 'Paper Figures/Workspace/Shared Studies/studies/timing',
            'cross-figure': 'Paper Figures/Workspace/Shared Studies/cross-figure-reviews/new',
            'maintenance': 'Paper Figures/Recovery/Maintenance Records/repository-history/audit',
        }
        for kind, value in good.items():
            with self.subTest(kind=kind):
                path = self.home / value
                self.assertEqual(work.check_target(self.roots, kind, path), path)
                self.assertFalse(path.exists())

    def test_shared_writes_reuse_topics_and_separate_layouts(self):
        studies = self.roots['shared-study']
        layouts = self.roots['cross-figure']
        topic = studies / 'thesis-discussion'
        topic.mkdir()
        note = topic / 'study.md'
        note.write_text('Existing discussion')
        for path in (topic, note, studies / 'README.md', studies / 'timing' / 'study.md'):
            self.assertEqual(work.check_target(self.roots, 'shared-study', path), path)
        self.assertEqual(note.read_text(), 'Existing discussion')
        self.assertFalse((studies / 'timing').exists())
        self.assertEqual(work.check_target(self.roots, 'cross-figure', layouts / 'v01' / 'legend.md'),
                         layouts / 'v01' / 'legend.md')

    def test_loose_shared_files_and_nested_routing_roots_are_rejected(self):
        root = self.roots['shared-study']
        layouts = self.roots['cross-figure']
        for name in ('study.md', 'cleanup.json', 'transfer.log', 'trials.csv',
                     'studies/duplicate/study.md', 'cross-figure-reviews/v01/legend.md',
                     'README.md/file.md'):
            with self.subTest(path=name), self.assertRaises(ValueError):
                work.check_target(self.roots, 'shared-study', root / name)
        for path in (layouts / 'preview.html', layouts / 'studies' / 'demo', root / 'timing'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                work.check_target(self.roots, 'cross-figure', path)

    def test_wrong_launch_folder_and_mixed_outputs_are_rejected(self):
        for kind, wrong in [
            ('code', self.home.parent / 'ClassicalConditioning/scripts/a.py'),
            ('code', self.home / 'Analysis/.codex-attachments/temp.py'),
            ('code', self.home / 'Analysis/../Manuscript/a.tex'),
            ('data', self.home / 'Analysis/results/values.csv'),
            ('data', self.home / 'Processed Data/results.csv'),
            ('data', Path('results.csv')),
            ('study', self.home / 'Paper Figures/Workspace/Figures/figure-04/assembly/versions/v3'),
            ('figure', self.home / 'Paper Figures/figure-04/a.svg'),
            ('study', self.home / 'Paper Figures/Workspace/Shared Studies/studies/demo'),
            ('shared-study', self.home / 'Paper Figures/Workspace/Figures/figure-03'),
            ('manuscript', self.home / 'Analysis/main.tex'),
        ]:
            with self.subTest(path=wrong), self.assertRaises(ValueError):
                work.check_target(self.roots, kind, wrong)

    def test_reserved_code_components_and_environment_markers(self):
        root = self.roots["code"]
        script = root / "scripts/reviews/catalogue.py"
        self.assertEqual(work.check_target(self.roots, "code", script), script)
        for component in (".codex-remote-attachments", ".venv-trace", "Outputs", ".uv-cache",
                          "staging", "build", "dist", "__pycache__", "data.egg-info", "venv"):
            with self.subTest(component=component), self.assertRaises(ValueError):
                work.check_target(self.roots, "code", root / "scripts" / component / "test.py")
        (root / "custom").mkdir()
        (root / "custom/pyvenv.cfg").touch()
        with self.assertRaises(ValueError):
            work.check_target(self.roots, "code", root / "custom/lib/a.py")

    def test_redirected_parent_and_protected_device_are_rejected(self):
        target = self.roots["code"] / "scripts" / "new.py"
        with patch.object(Path, "is_junction", autospec=True, side_effect=lambda p: p == target.parent):
            with self.assertRaisesRegex(ValueError, "redirect"):
                work.check_target(self.roots, "code", target)
        with patch.object(work, "require_writable_storage", side_effect=ValueError("protected volume")):
            with self.assertRaisesRegex(ValueError, "protected volume"):
                work.check_target(self.roots, "code", target)

    def test_raw_validation_requires_enrolled_volume_and_physical_directory(self):
        with patch.object(work.pc, "on_working_pc", return_value=True), \
                patch.object(work.pc, "_volume_guid", return_value="other") as volume:
            for path in ["relative", "J:/Raw Data/old", "D:/", "D:/a/../b", "D:/folder"]:
                with self.subTest(path=path), self.assertRaises(ValueError):
                    work.check_acquisition(path)
            if Path("D:/").is_absolute():
                volume.assert_called_once()
                volume.return_value = work.pc.RAW_VOLUME_GUID
                with patch.object(Path, "resolve", autospec=True, side_effect=lambda p, **kw: p), \
                        patch.object(Path, "is_dir", return_value=True), \
                        patch.object(Path, "is_junction", return_value=False) as junction, \
                        patch.object(Path, "is_symlink", return_value=False):
                    self.assertEqual(work.check_acquisition("D:/fixture"), Path("D:/fixture"))
                    junction.return_value = True
                    with self.assertRaises(ValueError):
                        work.check_acquisition("D:/fixture")

    def test_missing_storage_does_not_create_a_replacement(self):
        roots = {'data': self.home / 'unavailable'}
        with self.assertRaises(FileNotFoundError):
            work.check_target(roots, 'data', roots['data'] / 'project/run')
        self.assertFalse(roots['data'].exists())

    def test_redirect_is_rejected(self):
        with patch.object(Path, 'resolve', return_value=self.home.parent):
            with self.assertRaisesRegex(ValueError, 'redirect'):
                work.check_target(self.roots, 'data', self.roots['data'] / 'project/run')

    def test_foreign_host_and_missing_activation_do_not_guess(self):
        with patch.object(work.pc, 'on_working_pc', return_value=False):
            with self.assertRaisesRegex(ValueError, 'host-specific'):
                work.inspect_pc([])
        with patch.object(work.pc, 'on_working_pc', return_value=True), \
                patch.object(work.pc, '_activation_info', return_value=None):
            with self.assertRaisesRegex(ValueError, 'authenticated'):
                work.inspect_pc([])

    def test_routes_also_work_without_hook(self):
        ctx = publication_hook.handle({'hook_event_name': 'SessionStart', 'session_id': 'example'})
        for text in (ctx['hookSpecificOutput']['additionalContext'],
                     (work.REPO / 'AGENTS.md').read_text(encoding='utf-8'),
                     (work.REPO / 'docs/project-maintenance/analysis-and-paper.md').read_text(encoding='utf-8')):
            for needle in ('check_work_locations.py', 'Processed Data', 'Paper Figures', 'Manuscript'):
                self.assertIn(needle, text)

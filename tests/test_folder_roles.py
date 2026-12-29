"""Folder routing checks without writing fixtures or opening external storage."""
import importlib.util
from pathlib import Path
import stat
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".agents/skills/analysis-commit-review/scripts/folder_review.py"
spec = importlib.util.spec_from_file_location("folder_review", SCRIPT)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)
MAP = (ROOT / "docs/project-maintenance/folder-roles.md").read_text(encoding="utf-8")


class FolderRoles(unittest.TestCase):
    def setUp(self):
        self.roles = review.parse_roles(MAP)

    def test_map_requires_safe_unique_paths(self):
        for name in ("..", "/outside", "X:/outside", "Analysis", "unknown/child"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                review.parse_roles(MAP + f"\n| `{name}` | Tree | example |")

    def test_new_and_existing_scopes(self):
        for name in ("scripts/paper/figure_99/assembly/build_panel.py",
                     "docs/project-maintenance/topic-name.md", "tests/test_topic.py"):
            self.assertIsNone(review.new_path_issue(self.roles, name))
        for name in ("outputs/old/run.txt", "records/scientific-evidence/audits/report.md",
                     "records/repository-history/new.md", "records/frozen-analyses/example/new.json",
                     "src/other/main.py", "docs/analysis/test.md",
                     "scripts/run.py", "docs/paper/Bad name.md", "src/classical_conditioning/BadName.py"):
            self.assertTrue(review.new_path_issue(self.roles, name))

    def test_shelf_pattern_is_scoped(self):
        self.assertEqual(review.role_for(self.roles, "Paper Figures/figure-09"), "Tree")
        for name in ("Paper Figures/figure-9", "Paper Figures/figure-ab", "Analysis/figure-09"):
            self.assertIsNone(review.role_for(self.roles, name))

    def test_home_redirects_and_unknown_children(self):
        inspected = []
        def inspect(home, child):
            self.assertNotEqual(home, child)
            inspected.append(child)

        def listing(path):
            result = MagicMock()
            if path == ROOT.parent:
                def entry(name, attr):
                    info = SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=attr)
                    return SimpleNamespace(name=name, stat=lambda follow_symlinks: info)
                result.__enter__.return_value = [entry("unowned", 0), entry("redirect", 1024)]
            return result

        with patch.object(review.os, "scandir", side_effect=listing):
            result = review.check_folders(ROOT.parent, [{"status": "A ", "path": "outputs/a.csv"}], inspect)
        self.assertIn(".", result["checked"])
        self.assertEqual(result["issues"], ["New file under Hold: Analysis/outputs/a.csv",
                                            "Redirect skipped: redirect", "Unassigned folder: unowned"])
        self.assertNotIn(ROOT.parent / "redirect", inspected)


if __name__ == "__main__":
    unittest.main()

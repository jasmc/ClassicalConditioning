"""Guide maintenance tests using in-memory Markdown, without a temporary checkout."""
from datetime import date
import importlib.util
from pathlib import Path
import stat
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".agents/skills/chat-artifact-review/scripts/guide_review.py"
spec = importlib.util.spec_from_file_location("project_guide_review", SCRIPT)
guide = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guide)


class GuideReviewTests(unittest.TestCase):
    def setUp(self):
        self.home = ROOT.parent
        self.index, self.chapter, *_, self.history = guide.PAGES
        self.files = {name: "# Page\n" for name in guide.PAGES}
        self.files[self.index] += "## Review queue\n" + "\n".join(
            f"[Read](<{name}>)" for name in guide.PAGES[1:])
        self.files[self.history] += "**Guide review baseline · 2026-12-29**\n"
        self.probes = []

    def scan(self, day=date(2026, 12, 31), milestone=False):
        def inspect(home, path):
            self.probes.append(path)
            name = path.relative_to(home).as_posix()
            if name == "redirect":
                raise ValueError("redirected path")
            if name not in self.files:
                raise FileNotFoundError(name)
            return SimpleNamespace(st_mode=stat.S_IFREG, st_size=len(self.files[name]))

        def read(path, **kwargs):
            return self.files[path.relative_to(self.home).as_posix()]

        with patch.object(Path, "read_text", read):
            return guide.check_guide(self.home, inspect, today=day, milestone=milestone)

    def test_calendar_rollover_ignores_routine_updates(self):
        report = self.scan()
        self.assertFalse(report["issues"])
        self.assertFalse(report["full_review_due"])
        self.files[self.history] += "## 1 January 2027 · Figure change\n"
        self.assertEqual(self.scan(date(2027, 1, 1))["full_review_due"], ["monthly review"])
        self.files[self.history] += "**Full guide review · 2027-01-02**\n"
        self.assertFalse(self.scan(date(2027, 1, 3))["full_review_due"])

    def test_milestone_is_independent_of_calendar(self):
        self.assertEqual(self.scan(milestone=True)["full_review_due"], ["publication milestone"])

    def test_invalid_or_future_dates_cannot_clear_review(self):
        for day in ("2026-02-30", "2027-01-01", "unknown"):
            self.files[self.history] = f"# History\n**Full guide review · {day}**\n"
            report = self.scan()
            self.assertTrue(report["issues"])
            self.assertTrue(report["full_review_due"])

    def test_missing_chapter_or_unlinked_page(self):
        self.files.pop(self.chapter)
        self.assertTrue(any(self.chapter in problem for problem in self.scan()["issues"]))
        self.files[self.chapter] = "# Restored\n"
        self.files[self.index] = self.files[self.index].replace(f"[Read](<{self.chapter}>)", "")
        self.assertTrue(any("index needs a link" in problem for problem in self.scan()["issues"]))

    def test_missing_queue_and_empty_history(self):
        self.files[self.index] = self.files[self.index].replace("## Review queue", "## Elsewhere")
        self.files[self.history] = "   "
        report = self.scan()
        self.assertTrue(any("review queue" in s for s in report["issues"]))
        self.assertNotIn(self.history, report["pages"])
        self.assertTrue(report["full_review_due"])

    def test_local_headings_and_lines(self):
        self.files["my file.md"] = "# Cue test\n## Cue test\n"
        self.files[self.chapter] += "[Here](#page) [duplicate](my%20file.md#cue-test-1) [code](<my file.md#L1-L2>)"
        report = self.scan()
        self.assertEqual(report["verified_fragments"], 3)
        self.assertFalse(report["issues"])
        self.files["my file.md"] = "# Cue test\n"
        problems = self.scan()["issues"]
        self.assertTrue(any("missing section" in s for s in problems))
        self.assertTrue(any("invalid line range" in s for s in problems))

    def test_forbidden_links_are_never_probed(self):
        self.files[self.chapter] += (
            "[url](file:///Z:/raw) [absolute](Z:/file) [encoded](Z%3A/file) "
            "[share](//host/share/file) [web](https://example.org) "
            "[escape](%2e%2e/file) [link](redirect)")
        report = self.scan()
        self.assertEqual(len(report["skipped_external"]), 5)
        self.assertEqual(len(report["issues"]), 2)
        self.assertEqual(set(self.probes), {self.home / name for name in (*guide.PAGES, "redirect")})

    def test_shared_instructions_route_to_owners_without_numbered_figures(self):
        workflow = (ROOT / "docs/project-maintenance/analysis-and-paper.md").read_text(encoding="utf-8")
        section = workflow.split("## Maintain the reading guide\n", 1)[1].split("\n## ", 1)[0]
        self.assertIn(f"(<../../../{guide.PAGES[0]}#chapter-maintenance>)", section)
        self.assertIn(f"(<../../../{guide.PAGES[-1]}>)", section)
        numbered = r"(?i)\bfig(?:ure)?s?[. _-]*\d"
        self.assertNotRegex(workflow, numbered)
        self.assertIn("figures/README.md#analysis-and-comparison-records", workflow)
        self.assertIn("## Analysis and comparison records",
                      (ROOT / "docs/paper/figures/README.md").read_text(encoding="utf-8"))
        for relative in ("AGENTS.md", ".agents/skills/analysis-commit-review/SKILL.md",
                         ".agents/skills/chat-artifact-review/SKILL.md"):
            text = (ROOT / relative).read_text(encoding="utf-8")
            self.assertIn("analysis-and-paper.md#maintain-the-reading-guide", text)
            self.assertNotRegex(text, numbered)


if __name__ == "__main__":
    unittest.main()

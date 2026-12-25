"""PowerShell 7 workflow regressions using private launcher copies and inert tools."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

WINDOWS = Path(__file__).resolve().parents[1] / "scripts/workflows/windows"
PWSH = shutil.which("pwsh")

# The staged scripts resolve executables relative to the fixture pyproject.
# Only their executable suffixes change. No interpreter or producer is installed.
CHECK = r"""
$global:LASTEXITCODE = 0
if ($args[3] -ne 'raw' -or $args[4] -ne $RawDir -or
    $args[6] -ne 'data' -or $args[7] -ne $ProjectDir) { throw 'Incorrect location arguments' }
if ($RawDir -eq 'invalid') { $global:LASTEXITCODE = 1 }
"""

PREFLIGHT = r"""
$global:LASTEXITCODE = 0
if ($args[2] -ne '--raw-dir' -or $args[3] -ne $RawDir -or
    $args[4] -ne '--project-dir' -or $args[5] -ne $ProjectDir) { throw 'Incorrect selection arguments' }
$fixture = Get-Content -Raw -LiteralPath 'fixture.json' | ConvertFrom-Json
$second = Test-Path -LiteralPath 'launch.txt'
if ($RawDir -eq 'invalid') { $global:LASTEXITCODE = 1; return }
if ($fixture.blocked) {
    @{status='blocked'; config_path=$fixture.old} | ConvertTo-Json
    return
}
$ids = if ($second) { $fixture.after } else { $fixture.before }
if ($args -notcontains '--allow-incomplete') { throw 'Missing stage switch' }
$status = 'ready_partial'
@{status=$status; config_path=$fixture.fresh; selected_recording_ids=@($ids)} | ConvertTo-Json
"""

CLI = r"""
$global:LASTEXITCODE = 0
if (Test-Path -LiteralPath 'launch.txt') { throw 'Duplicate dispatch' }
if ($args[0] -ne 'run-pipeline' -or $args[1] -ne '--config') { throw 'Unexpected operation' }
Set-Content -LiteralPath 'launch.txt' -Value $args[2]
"""


@unittest.skipUnless(PWSH, "PowerShell 7 is required for Windows workflow dispatch")
class WindowsWorkflowGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        version = subprocess.check_output(
            [PWSH, "-NoProfile", "-NonInteractive", "-Command", "$PSVersionTable.PSVersion.Major"],
            text=True, timeout=30,
        )
        if int(version.strip()) != 7:
            raise unittest.SkipTest("Requires PowerShell 7")

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="plan20-windows-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        (self.root / "pyproject.toml").touch()
        self.windows = self.root / "scripts/workflows/windows"
        for source in WINDOWS.rglob("*.ps1"):
            dest = self.windows / source.relative_to(WINDOWS)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(source.read_text(encoding="utf-8").replace(".exe'", ".ps1'"), encoding="utf-8")
        for env, stub in [(".venv", CHECK), (".venv-trace", PREFLIGHT)]:
            tools = self.root / env / "Scripts"
            tools.mkdir(parents=True)
            (tools / "python.ps1").write_text(stub)
            (tools / "classical-conditioning.ps1").write_text(CLI)
        self.raw = self.root / "synthetic input"
        self.raw.mkdir()
        self.project = self.root / "fixture project" / "run-v2"
        self.metadata = self.project / "Metadata"
        self.metadata.mkdir(parents=True)
        self.old = self.root / "configs/all3sTrace-full-windows.json"
        self.old.parent.mkdir()
        self.old.write_bytes(b"manual selection\r\n")
        self.fresh = self.metadata / "preflight/attempt/config.json"
        self.fresh.parent.mkdir(parents=True)
        self.fresh.write_bytes(b"fresh selection")
        self.launch = self.root / "launch.txt"
        self.ids = ["synthetic-a", "synthetic-b"]

    def dispatch(self, workflow, stage, *options, raw=None):
        result = subprocess.run(
            [PWSH, "-NoProfile", "-NonInteractive", "-File", self.windows / f"{workflow}.ps1",
             "-Stage", stage, "-RawDir", raw or self.raw, "-ProjectDir", self.project, *options],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(self.old.read_bytes(), b"manual selection\r\n")
        self.assertEqual(self.fresh.read_bytes(), b"fresh selection")
        return result

    def trace(self, *, blocked=False, after=None, active=None, raw=None):
        selection = dict(old=str(self.old), fresh=str(self.fresh), blocked=blocked,
                         before=self.ids, after=self.ids if after is None else after)
        (self.root / "fixture.json").write_text(json.dumps(selection))
        summary = dict(status="complete", recording_ids=self.ids, candidate_runner_status="complete",
                       active_recording_ids=self.ids if active is None else active)
        (self.metadata / "all3sTrace-full_pipeline_run.json").write_text(json.dumps(summary))
        return self.dispatch("trace", "pipeline", "-AllowIncomplete", raw=raw)

    def test_trace_launches_only_fresh_selection(self):
        result = self.trace()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.launch.read_text().strip(), str(self.fresh))

    def test_trace_rejects_blocked_selection_despite_existing_config(self):
        result = self.trace(blocked=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing fresh Trace selection", result.stderr)
        self.assertFalse(self.launch.exists())

    def test_trace_rejects_selection_change_with_same_count(self):
        result = self.trace(after=["synthetic-a", "synthetic-c"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Trace recordings changed", result.stderr)
        self.assertEqual(self.launch.read_text().strip(), str(self.fresh))

    def test_trace_rejects_stale_active_recordings_in_complete_summary(self):
        result = self.trace(active=["synthetic-a", "synthetic-c"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Pipeline summary is not complete", result.stderr)
        self.assertEqual(self.launch.read_text().strip(), str(self.fresh))

    def test_all_stages_stop_on_invalid_input(self):
        for workflow, stage in [("trace", "pipeline"), ("trace", "process-ingested"),
                                ("delay", "pipeline-analysis"), ("delay", "resume"),
                                ("delay", "complete-analysis")]:
            with self.subTest(stage=stage):
                if stage == "pipeline":
                    result = self.trace(raw="invalid")
                    error = "Trace preflight failed"
                else:
                    result = self.dispatch(workflow, stage, raw="invalid")
                    error = "Acquisition or run path failed validation"
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
                self.assertFalse(self.launch.exists())

    def test_delay_resume_rejects_stale_configuration_and_inventory(self):
        config = self.metadata / "allDelay-full-pipeline-config.json"
        inventory = self.metadata / "recording_inventory.json"
        for stale, error in [("config", "Saved Delay configuration"), ("inventory", "source SHA-256 hashes")]:
            with self.subTest(stale=stale):
                source = str(self.raw)
                config.write_text(json.dumps(dict(raw_dir="former" if stale == "config" else source,
                                                  save_dir=str(self.project), experiment="allDelay")))
                inventory.write_text(json.dumps(dict(input_root="former" if stale == "inventory" else source,
                                                     source_hashes_included=True)))
                original = config.read_bytes()
                result = self.dispatch("delay", "resume", "-InventoryProcessId", "0")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
                self.assertEqual(config.read_bytes(), original)
                self.assertFalse(self.launch.exists())

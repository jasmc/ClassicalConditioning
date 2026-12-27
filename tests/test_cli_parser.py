"""Command-line contracts checked without opening recordings or starting a stage."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from classical_conditioning import cli


class IntakeParserTests(unittest.TestCase):
    def setUp(self):
        self.parser = cli.build_parser()
        self.paths = ["--input-dir", "inputs", "--project-dir", "project"]

    def test_single_and_batch_share_row_defaults_and_types(self):
        for command in ("intake", "intake-batch"):
            with self.subTest(command=command):
                args = self.parser.parse_args([command, *self.paths])
                self.assertEqual(args.input_dir, Path("inputs"))
                self.assertEqual(args.project_dir, Path("project"))
                self.assertIsNone(args.recording_id)
                self.assertFalse(args.overwrite)
                self.assertEqual((args.chunk_rows, args.preview_rows), (250_000, 25))
                custom = self.parser.parse_args(
                    [command, *self.paths, "--chunk-rows", "101", "--preview-rows", "0"]
                )
                self.assertEqual((custom.chunk_rows, custom.preview_rows), (101, 0))

    def test_batch_dispatch_preserves_repeated_filter_order(self):
        with (
            patch.object(cli, "ensure_supported_runtime"),
            patch.object(cli, "intake_recordings") as batch,
            redirect_stdout(io.StringIO()),
        ):
            cli.main([
                "intake-batch", *self.paths, "--recording-id", "b", "--recording-id", "a",
                "--keep-condition", "control", "--keep-condition", "delay", "--overwrite",
            ])
        batch.assert_called_once_with(
            input_dir=Path("inputs"), project_dir=Path("project"),
            recording_ids=["b", "a"], keep_conditions=["control", "delay"],
            chunk_rows=250_000, preview_rows=25, overwrite=True,
        )

    def test_help_and_invalid_arguments_exit_before_dispatch(self):
        for argv, status, message in (
            (["intake-batch", "--help"], 0, "--keep-condition"),
            (["intake", *self.paths, "--chunk-rows", "many"], 2, "--chunk-rows"),
            (["retry-intake", *self.paths], 2, "--recording-id"),
            (["inventory", "--input-dir", "inputs", "--preview-rows", "5"], 2, "--preview-rows"),
        ):
            with self.subTest(argv=argv):
                with (
                    redirect_stdout(io.StringIO()) as out,
                    redirect_stderr(io.StringIO()) as err,
                    self.assertRaises(SystemExit) as exit_context,
                ):
                    self.parser.parse_args(argv)
                self.assertEqual(exit_context.exception.code, status)
                self.assertIn(message, (out if status == 0 else err).getvalue())

    def test_recipe_aliases_still_select_their_distinct_defaults(self):
        for command, recipe in (
            ("preprocess", "grid700-preprocess"),
            ("activity-metrics", "tail-candidate-grid700"),
        ):
            argv = [command, "--project-dir", "project", "--recording-id", "a"]
            with self.subTest(command=command):
                self.assertEqual(self.parser.parse_args(argv).recipe, recipe)
                for alias in ("grid700", " Grid700 ", recipe):
                    self.assertEqual(self.parser.parse_args([*argv, "--recipe", alias]).recipe, recipe)

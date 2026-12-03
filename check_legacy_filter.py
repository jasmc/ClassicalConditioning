"""Verify the closed-form native-grid filter against the numbered helper."""
import ast
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd


path = Path("legacy/helpers/analysis_utils.py")
module = ast.parse(path.read_text(encoding="utf-8-sig"))
names = {"rolling_window", "filter_data", "calculate_vigor_fast_pure_numpy"}
definitions = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in names]
assert {node.name for node in definitions} == names
time_column = "Trial time (frame)"
scope = {"np": np, "pd": pd, "config": SimpleNamespace(time_trial_frame_label=time_column)}
exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)

rng = np.random.default_rng(34951)
angles = rng.normal(0, .7, (800, 16))
angles[:, -1] = 0
columns = [f"Angle of point {index} (deg)" for index in range(16)]
frame = pd.DataFrame(np.rad2deg(angles).cumsum(axis=1), columns=columns)
frame.insert(0, time_column, np.arange(len(angles)))
actual = scope["filter_data"](frame, 3, 10).iloc[:, -1].to_numpy()
distal = angles.sum(axis=1) - (angles[:, 14] + 2 * angles[:, 15]) / 6
expected = pd.Series(np.rad2deg(distal)).rolling(10, center=True).mean().dropna().to_numpy(dtype=np.float32)
np.testing.assert_array_equal(actual, expected)
np.testing.assert_allclose(
    scope["calculate_vigor_fast_pure_numpy"](actual, 700),
    abs(np.diff(expected, prepend=expected[0])) * .7,
    rtol=2e-7, atol=1e-8,
)
print(f"Verified all {len(expected)} centred filtered angles exactly at float32 and speeds to float32 tolerance.")

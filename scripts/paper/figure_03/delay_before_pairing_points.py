"""Screen pre-first-pairing training measurements for display beside the masked trajectory."""
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from classical_conditioning.pc_working_storage import recorded_input_hash
from classical_conditioning.analysis.cs_us_windows import event_windows, grid_edges
from scripts.paper.figure_03.delay_trajectory_bands import DATA, NAME, digest


def build():
    out = DATA/NAME
    manifest = json.loads((out/"manifest.json").read_text())
    for file in ("fish.csv","points.csv"):
        assert digest(out/file)==manifest["files"][file]
    trial_file = DATA/"delay-cs-us-event-window-shard-20261207-v1/trials.parquet"
    if digest(trial_file) != recorded_input_hash(manifest["inputs"], trial_file):
        raise ValueError("Trial ledger differs from the trajectory input")
    index = ["fish","trial"]
    points = pd.read_csv(out/"points.csv").set_index(index)
    keys = points.index[points.reason.eq("before prior pairing/opportunity")]
    assert points.loc[keys,"smooth"].isna().all()
    trials = pd.read_parquet(trial_file).set_index(index).loc[keys]
    windows = [event_windows(r.cue_ms,r.cue_ms+r.endpoint_relative_ms,100) for r in trials.itertuples()]
    measured = ~trials.shock_overlap_100ms
    for j,side in enumerate(("baseline","response")):
        expected = [np.diff(grid_edges(epoch,w[j]))[0] if pd.notna(epoch)
                    else np.ceil((w[j][1]-w[j][0])*.7)
                    for epoch,w in zip(trials.capture_epoch_ms,windows,strict=True)]
        valid = trials[f"{side}_valid_nodes_100ms"]
        moving = trials[f"{side}_moving_nodes_100ms"]
        measured &= (valid/expected>=.90) & (moving/valid.replace(0,np.nan)>=.10)
    result = trials.log_difference_100ms.where(measured).rename("raw").reset_index()
    pre = pd.read_csv(out/"fish.csv").set_index("fish").pre_center
    result["centered"] = result.raw-result.fish.map(pre)
    result["physically_measurable"] = result.raw.notna()
    result["eligible_for_training_search"] = False
    with TemporaryDirectory(dir=out) as folder:
        stage = Path(folder)
        name = "points-before-pairing.csv"
        result.to_csv(stage/name,index=False)
        shutil.copyfile(__file__,stage/"before-pairing-producer.py")
        report = {"scope":"Descriptive pre-first-pairing/opportunity dots only; all excluded from training search.",
                  "primary_run_sha256":digest(out/"manifest.json"),"command":sys.argv,"files":{
                      p.name:digest(p) for p in stage.iterdir()}}
        (stage/"before-pairing-manifest.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        for file in (name,"before-pairing-producer.py","before-pairing-manifest.json"):
            os.rename(stage/file,out/file)


if __name__=="__main__":
    build()

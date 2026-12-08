"""Vary the single fitted control day, keeping the focal day excluded throughout."""
import hashlib
import json
import os
import shutil
import sys
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from scripts.paper.figure_03.delay_trajectory_bands import DATA, NAME, digest, simultaneous_band


def build():
    out = DATA/NAME
    manifest = json.loads((out/"manifest.json").read_text())
    for file in ("fish.csv","points.csv"):
        assert digest(out/file)==manifest["files"][file]
    fish = pd.read_csv(out/"fish.csv",dtype={"day":str,"center_day":str}).set_index("fish")
    points = pd.read_csv(out/"points.csv")
    paths = points.loc[points.trial.between(16,64)].pivot(index="fish",columns="trial",values="smooth").loc[fish.index]
    controls = fish.loc[fish.condition.eq("Control") & paths.notna().any(axis=1)]
    rows = []
    for fid, f in fish.iterrows():
        donors = controls.loc[controls.stratum.eq(f.stratum) & controls.day.ne(f.day)]
        def order(day):
            return (hashlib.sha256(f"delay-trajectory-band-v1|{f.stratum}|{day}".encode()).hexdigest(),day)
        for rank, day in enumerate(sorted(set(donors.day),key=order)):
            fit = donors.index[donors.day.eq(day)]
            rest = donors.index[donors.day.ne(day)]
            center = paths.loc[fit].median(axis=0).to_numpy()
            curves = paths.loc[rest].to_numpy()
            lower,q = simultaneous_band(center,curves)
            path = paths.loc[fid].to_numpy()
            overlap = np.isfinite(path) & np.isfinite(center)
            assessed = bool(overlap.any() and np.isfinite(q))
            flag = bool(np.any((path<lower) & (path<0))) if assessed else None
            joint = bool(assessed and f.repeat_assessable)
            joint_flag = bool(flag and f.repeat_flag) if joint else None
            if rank==0:
                assert f.center_day==day and assessed==f.training_assessable
                assert not assessed or flag==f.training_flag
                assert joint==f.joint_assessable and (not joint or joint_flag==f.joint_flag)
            rows.append(dict(fish=fid,condition=f.condition,series=f.series,focal_day=f.day,center_day=day,
                       center_order=rank,center_ids="|".join(fit),n_searchable=int(overlap.sum()),
                       reference_n=int(np.isfinite(curves-center).any(axis=1).sum()),q=q,
                       training_assessable=assessed,training_flag=flag,joint_assessable=joint,joint_flag=joint_flag))
    result = pd.DataFrame(rows)
    repeat = []
    for fid, f in fish.iterrows():
        part = result.loc[result.fish.eq(fid)]
        repeat.append(dict(fish=fid,condition=f.condition,series=f.series,n_possible=len(part),
                           n_training_assessable=int(part.training_assessable.sum()),n_training_flag=int(part.training_flag.eq(True).sum()),
                           n_joint_assessable=int(part.joint_assessable.sum()),n_joint_flag=int(part.joint_flag.eq(True).sum())))
    with TemporaryDirectory(dir=out) as folder:
        stage = Path(folder)
        outputs = {"center-day-runs.csv":result,"center-day-fish.csv":pd.DataFrame(repeat)}
        for name,frame in outputs.items():
            frame.to_csv(stage/name,index=False)
        shutil.copyfile(__file__,stage/"center-day-producer.py")
        report = {"scope":"Every possible disjoint fit day in exact stratum, maintaining focal-day holdout, training masks and same calibration threshold. This sensitivity holds early Test fixed. Missing fitted/calibration support produces open assessments. Alternative days share observations and cannot be treated as independent data.",
                  "primary_run_sha256":digest(out/"manifest.json"),"command":sys.argv,
                  "reproduction":"Primary rank-zero split checked for center day, training and joint calls.",
                  "files":{p.name:digest(p) for p in stage.iterdir()}}
        (stage/"center-day-manifest.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        for file in (*outputs,"center-day-producer.py","center-day-manifest.json"):
            os.rename(stage/file,out/file)


if __name__=="__main__":
    build()

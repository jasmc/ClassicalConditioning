"""Descriptive study of the E-only 700 Hz run. No selection or inference."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import numpy as np
import pandas as pd
from classical_conditioning.artifacts import sha256_file as sha, write_json_atomic
from classical_conditioning.preprocessing.bout_detector import SELECTED_SPEED_COLUMN as SPEED
from classical_conditioning.preprocessing.frame_clock import verify_frame_identity, frame_clock, CAPTURE_COLUMNS
from classical_conditioning.analysis.cs_us_windows import grid_edges
from scripts.workflows.delay.experiment_e import RUN, PROJECT
from scripts.paper.figure_02 import population as reference

OUT = RUN.with_name('experiment-E-vigor-study-20261229-v1')
STUDY = Path('F:/Analysis + Paper/Paper Figures/Workspace/Figures/figure-additional/assembly/studies/mk801-puromycin/experiment-E-vigor-20261229-v1')
CHAT = '01a2b8ca-7233-7e93-8775-7b43775441b2'
LEDGER = 'd8ab84047ac3f95c8027085d23ed194bf0438878af714fe583f0251ad84455d1'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path, digest):
    check(sha(path)==digest, str(path))
    return json.loads(path.read_bytes())


def inputs():
    ledger = read(RUN/'analysis.json', LEDGER)
    pin = read(RUN/'manifest.json', ledger['manifest_sha256'])['inputs']
    roster = pin['inventory']
    for path, digest in pin['hashes'].items():
        check(sha(Path(path)) == digest, path)
    check(ledger['status']=='measurements complete, eligibility pending', 'generation status')
    check(set(roster)==set(ledger['fish']), 'roster')
    check(set(ledger['blocks'])==set(ledger['records'])==
          {f'{rid}/B{k}' for rid in roster for k in (1,2)}, 'missing recording')
    check(Counter((r['dose_mg_l'], r['arm']) for r in roster.values()) ==
          {(0,'delay'):16,(0,'control'):11,(5,'delay'):10,(5,'control'):11}, 'assignment')
    for rid,r in roster.items():
        check(not r['holds'] and set(r['blocks'])=={'1','2'} and
              (r['dose_mg_l'],r['exposure']) in {(0,'none'),(5,'training only')},rid)
    return ledger,roster


def trial_table(tag, ledger, roster):
    rid, key = tag.split('/B')
    k = int(key)
    b = ledger['blocks'][tag]
    r = roster[rid]
    path = Path(b['windows_path'])
    check(sha(path)==b['windows_sha256'], tag)
    t = pd.read_parquet(path)
    check(t.recording_id.eq(rid).all() and t.block.eq(k).all() and t.arm.eq(r['arm']).all()
          and t.mg_l.eq(r['dose_mg_l']).all() and t.schedule.eq(r['exposure']).all()
          and list(t.cs)==list(range(1,65 if k==1 else 61)), tag)
    t = t[t.phase.ne('startup')].copy()
    check(len(t)==60,tag)
    t['display'] = np.arange(60) + 60*(k-1)
    t['sheet'] = r['worksheet']['sheet']
    return t


def extract(tag,ledger,roster):
    rid, key = tag.split('/B')
    b = ledger['blocks'][tag]
    base = Path(ledger['records'][tag]['project'])
    t = trial_table(tag,ledger,roster)
    target = OUT/(tag.replace('/','-')+'.npz')
    folder = base/'Processed data'/rid
    tables = []
    hashes = {}
    columns = ['FrameID',*CAPTURE_COLUMNS]
    for stage, suffix, file, extra in [
        ('metrics','candidate-grid700','frame_activity_candidates-grid700',
         ['FrameStep','DeltaTimeMs',SPEED]),
        ('movement','movement-candidate-grid700','movement_state_candidates-grid700',
         ['valid','moving'])]:
        marker = base/'Metadata'/f'{rid}_{suffix}_complete.json'
        meta = read(marker,b['verified_markers'][stage])
        path = folder/(file+'.parquet')
        check(meta['recording_id']==rid and meta['status']=='complete' and
              sha(path)==meta[stage+'_sha256'],str(path))
        hashes[str(path)] = meta[stage+'_sha256']
        tables.append(pd.read_parquet(path,columns=columns+extra))
    frames,moving = tables
    verify_frame_identity(frames,moving)
    _,epoch = frame_clock(frames)
    speed = frames[SPEED].to_numpy(dtype=float)
    dt = frames.DeltaTimeMs.to_numpy(dtype=float)
    use = (moving.valid.to_numpy(dtype=bool) & moving.moving.to_numpy(dtype=bool)
           & frames.FrameStep.eq(1).to_numpy() & np.isfinite(dt) & (dt>0)
           & np.isfinite(speed) & (speed>0))
    ids = frames.FrameID.to_numpy(dtype=np.int64)[use]
    logs = np.log(speed[use])
    cells = np.full((60,40),np.nan)
    counts = np.zeros((60,40),dtype=np.int32)
    for i,cue in enumerate(t.itertuples()):
        if pd.notna(cue.missing):
            continue
        onset = int(cue.logged_beg_ms)
        edges = np.searchsorted(ids,grid_edges(epoch,range(onset-20000,onset+20001,1000)))
        counts[i] = np.diff(edges)
        for j,(a,z) in enumerate(zip(edges,edges[1:])):
            if z>a:
                cells[i,j] = np.median(logs[a:z])
        for lo,hi,value in [(onset-15000,onset-100,cue.baseline_log_median),
                            (onset+100,int(cue.endpoint_ms)-100,cue.response_log_median)]:
            a,z = np.searchsorted(ids,grid_edges(epoch,(lo,hi)))
            check(np.isclose(np.median(logs[a:z]) if z>a else np.nan, value,
                             rtol=0,atol=1e-12,equal_nan=True), f'{tag} CS{cue.cs}')
    with target.open('xb') as f:
        np.savez_compressed(f,logs=cells,counts=counts)
    with np.load(target) as f:
        np.testing.assert_equal(f['logs'],cells)
    print(tag,flush=True)
    return hashes, target.name, sha(target)


def main():
    check(Path.cwd()==PROJECT and OUT.resolve()==OUT,'location')
    reference.inputs()
    for layout in ('main','alternative'):
        reference.require_artwork(reference.artwork(layout),layout)
    ledger,roster = inputs()
    OUT.mkdir()
    manifest = dict(chat=CHAT,producer=sha(Path(__file__)),source=LEDGER,files={},artifacts={},
                    reference=reference.ART_SHA,command='python -B -m scripts.workflows.delay.experiment_e_bins')
    with ThreadPoolExecutor(3) as pool:
        for hashes, name,digest in pool.map(lambda tag:extract(tag,ledger,roster),sorted(ledger['blocks'])):
            manifest['files'][name] = digest
            manifest['artifacts'].update(hashes)
    check(len(manifest['files'])==96,'incomplete')
    write_json_atomic(OUT/'manifest.json',manifest)


if __name__=='__main__':
    main()

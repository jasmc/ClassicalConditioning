"""E only. Adapted from the December 24 spaced-retention producer pinned below.

Read previous stages without modifying the previous run. Publish descriptive
measurements for eligibility review only. Run as a module with --check or --start.
"""
from pathlib import Path
import collections, csv, json, os, shutil, subprocess, sys, traceback
from datetime import datetime, timezone
from importlib.metadata import version
import numpy as np
import pandas as pd
from classical_conditioning.intake import RecordingSources, intake_recording
from classical_conditioning.config.experiments import resolve_condition

from classical_conditioning.analysis import candidate_runner as engine
from classical_conditioning.analysis import cs_us_windows as windows
from classical_conditioning.analysis.movement_state import resolve_candidate_metric_source, build_candidate_movement_state
from classical_conditioning.preprocessing.candidate_metrics_from_corrected_frames import (
    build_candidate_activity_metrics_from_corrected, verify_capture_metric_clock)
from classical_conditioning.preprocessing.corrected_frame_preprocessing import (
    build_corrected_preprocessing, ALIGNMENT_NAME, MARKER_SUFFIX)
from classical_conditioning.preprocessing.bout_detector import SELECTED_SPEED_COLUMN, DETECTOR_SETTINGS
from classical_conditioning.preprocessing.frame_clock import (
    attach_grid_onset_status, frame_clock, verify_frame_identity, CAPTURE_COLUMNS)
from classical_conditioning.ingestion.protocol_verification import evaluate_protocol, verify_recording_protocol, REPORT_NAME
from classical_conditioning.config.spaced_delay import experiment_id, map_cue, pairs
from classical_conditioning.artifacts import sha256_file, write_json_atomic, load_and_verify_source_manifest
from classical_conditioning.protected_storage import require_writable_storage

PROJECT = Path("F:/Analysis + Paper/Analysis")
ROOT = PROJECT.parent/"Processed Data/paper-behavioral-reanalysis/puromycin-B-20261206-v1"
OLD = ROOT/"current-cohort-20261224-v1"
RUN = ROOT/"experiment-E-training-only-20261229-v1"
CAT = ROOT.parent/"fish-experiment-memberships-20261229-v01/fish-catalogue.tsv"
INTAKE = RUN/"manifest.json"
CHAT = "01a2b8ca-7233-7e93-8775-7b43775441b2"
CHECKPOINT = {
    OLD/"manifest.json": "105efe3d78b8aeb280a8363e34c09240939f18f516d272c602ed946f4d02f7d1",
    OLD/"analysis.json": "798e8dc84abbb4ee347a8613edbd623f6b36e462feeb26d067f435118665f9e1",
    OLD/"spaced-retention.py": "a5b94268b698385edefb635beeaaa705a9681cc61ac83c44d5db49776747a6e4",
}
SAVE = RUN/"analysis.json"
SOURCE = resolve_candidate_metric_source(metric_recipe=engine.METRIC_RECIPE_ID)
READ = lambda p: json.loads(p.read_bytes())
NOW = lambda: datetime.now(timezone.utc).isoformat()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def marker(project, rid, suffix):
    return project/"Metadata"/f"{rid}_{suffix}"


def window_rows(protocol, grid, block, role, experiment, reviewed):
    ids, values, epoch = grid
    events=protocol.sort_values("SourceOrder" if "SourceOrder" in protocol else "Beg",kind="stable")
    cues=list(events[events.Type.eq("Cycle")].itertuples(index=False))
    us=list(events[events.Type.eq("Reinforcer")].itertuples(index=False))
    shocks=windows.pulse_bounds(us)
    paired=pairs(block,role=="delay")
    require((len(cues),len(us))==((64,64) if block==1 else (60,44)),"block counts")
    require({str(k):v for k,v in paired.items()}==reviewed['pairs'],"unreviewed map")
    rows=[]
    for n,cue in enumerate(cues,1):
        beg=int(cue.Beg);paired_us=paired.get(n);start=None;missing=None
        if cue.GridOnsetStatus!="supported":
            missing=f"stimulus_onset_{cue.GridOnsetStatus}"
        if paired_us:
            u=us[paired_us-1]
            start=int(u.Beg)
            if getattr(u,'GridStartStatus',u.GridOnsetStatus)!='supported':
                missing=missing or 'unresolved_paired_us_onset'
        endpoint=windows.resolve_endpoint(beg,int(cue.End),9000,start)
        phase=map_cue(block,n)
        row=dict(block=block,cs=n,phase=phase,paired_us=paired_us,logged_beg_ms=beg,
                 endpoint_ms=endpoint,missing=missing,training_omission=phase in ('training','retraining') and
                 (role=='delay' or block==2) and paired_us is None)
        for margin,suffix in ((100,''),(0,'_zero_margin')):
            if missing:
                metrics=windows.summarize_vigor([],[])
                overlap=(None,None)
            else:
                bounds,_,hits,metrics=windows.evaluate_margin(ids,values,epoch,beg,endpoint,margin,shocks,paired_us)
                overlap=tuple(len(h) for h in hits)
                # Recompute the primary outcome on the original supported positive samples.
                if margin==100:
                    med=[]
                    for left,right in bounds:
                        a,z=np.searchsorted(ids,windows.grid_edges(epoch,(left,right)))
                        pos=values[a:z];pos=pos[pos>0]
                        med.append(float(np.median(np.log(pos))) if len(pos) else np.nan)
                    np.testing.assert_allclose(metrics['log_median_difference'],med[1]-med[0],rtol=0,atol=1e-12,equal_nan=True)
            row.update({name+suffix:value for name,value in metrics.items()})
            row['baseline_other_us'+suffix],row['response_other_us'+suffix]=overlap
        rows.append(row)
    return rows


def block_result(rid,k,roster,receipt,notify):
    out = RUN/'cases'/rid/f'block-{k}'
    pr = Path(receipt['project'])
    reuse = pr == OLD/'cases'/rid/f'block-{k}'
    require((pr == out or reuse) and pr.resolve()==pr and out.resolve()==out,'location changed')
    src=marker(pr,rid,'source_manifest.json')
    require(sha256_file(src)==receipt['source_manifest_sha256'],'intake receipt changed')
    name,artifacts,_=load_and_verify_source_manifest(pr,rid)
    info=READ(src)
    require({n:f['sha256'] for n,f in info['sources'].items()}==receipt['hashes'],'source identity changed')
    log=roster['blocks'][str(k)]['protocol']
    require(log['protocol_sha256']==receipt['hashes']['protocol'] and not log['issues'],'unreviewed protocol')
    experiment=experiment_id(k)
    if reuse:
        data = pr/'Processed data'/rid
        times = pd.read_parquet(data/'camera.parquet', columns=['AbsoluteTime']).AbsoluteTime
        report = evaluate_protocol(pd.read_parquet(data/'stimulus_events.parquet'), name,
                                   experiment_name=experiment,
                                   acquisition_bounds_ms=(int(times.min()), int(times.max())))
        report = json.loads(json.dumps(report))
        saved = READ(pr/'Quality checks'/rid/REPORT_NAME)
        for key in ('condition_id','events','expected_pairs','findings'):
            require(report[key] == saved[key], 'protocol changed ' + key)
    else:
        report = verify_recording_protocol(pr,rid,experiment_name=experiment,emit_warnings=False)
    require(report['condition_id'] == roster['blocks'][str(k)]['condition_id'], 'arm mismatch')
    hard=[item for item in report['findings'] if item['code']!='us_pulse_duration']
    require(not hard and report['condition_id'] and report['expected_pairs']==log['pairs'],'event evidence '+str(hard)[:330])
    chain={}
    def stage(label,m,build,check):
        if not m.exists():
            require(not reuse, 'missing checkpoint stage ' + label)
            notify(label)
            build()
        chain[label]=check()
    stage('grid700',marker(pr,rid,MARKER_SUFFIX),lambda:build_corrected_preprocessing(pr,rid,experiment_name=experiment),
          lambda:engine._verify_corrected_preprocess(pr,rid,experiment))
    stage('metrics',marker(pr,rid,SOURCE.metric_marker_suffix),lambda:build_candidate_activity_metrics_from_corrected(pr,rid),
          lambda:engine._verify_metrics(pr,rid,SOURCE))
    stage('movement',marker(pr,rid,SOURCE.movement_marker_suffix),
          lambda:build_candidate_movement_state(pr,rid,metric_recipe=SOURCE.metric_recipe),
          lambda:engine._verify_movement(pr,rid,SOURCE))
    notify('event windows')
    folder=pr/'Processed data'/rid;qc=pr/'Quality checks'/rid
    clock=verify_capture_metric_clock(pr,rid,READ(qc/SOURCE.metric_summary_name),require_alignment=True,
            movement_summary=READ(qc/SOURCE.movement_summary_name),allow_partial_observation=True)
    require(clock['grid']['rate_hz']==700,'unsupported rate')
    frames=pd.read_parquet(folder/SOURCE.metrics_name,columns=['FrameID','FrameStep','DeltaTimeMs',*CAPTURE_COLUMNS,SELECTED_SPEED_COLUMN])
    moving=pd.read_parquet(folder/SOURCE.movement_artifact_name,columns=['FrameID',*CAPTURE_COLUMNS,'valid','moving'])
    verify_frame_identity(frames,moving)
    _,epoch=frame_clock(frames)
    values=frames[SELECTED_SPEED_COLUMN].to_numpy(dtype=float)
    dt=frames.DeltaTimeMs.to_numpy(dtype=float)
    use=(moving.valid.to_numpy(dtype=bool)&moving.moving.to_numpy(dtype=bool)&frames.FrameStep.eq(1).to_numpy()
         &np.isfinite(dt)&(dt>0)&np.isfinite(values))
    grid=(frames.FrameID.to_numpy(dtype=np.int64)[use],values[use],epoch)
    events=folder/'stimulus_events.parquet'
    require(sha256_file(events)==artifacts['protocol']['sha256'],'protocol artifact mismatch')
    protocol=attach_grid_onset_status(pd.read_parquet(events),folder/ALIGNMENT_NAME,clock['alignment']['sha256'])
    rows=window_rows(protocol,grid,k,roster['arm'],experiment,log)
    pulses=protocol.loc[protocol.Type.eq('Reinforcer')].sort_values('SourceOrder' if 'SourceOrder' in protocol else 'Beg',kind='stable')
    ids,_,epoch=grid
    # Retain silence, alignment and validity separately for every US, including priming.
    frame_ids=frames.FrameID.to_numpy(dtype=np.int64)
    supported=moving.valid.to_numpy(dtype=bool)
    motion=moving.moving.to_numpy(dtype=bool)&supported
    pulse_qc=[]
    for j,u in enumerate(pulses.itertuples(index=False),1):
        sl=windows.grid_slice(frame_ids,epoch,(int(u.Beg),int(u.Beg)+5000))
        length=int(u.End-u.Beg)
        training=(19<=j<=64 if k==1 else 16<=j<=43)
        terminal=k==2 and j==44
        valid=int(supported[sl].sum());active=int(motion[sl].sum())
        duration_ok=length>475 if terminal else abs(length-(50 if k==1 and j<=18 else 100))<=25
        pulse_qc.append(dict(us=j,training=training,terminal=terminal,duration_ms=length,
                             status=u.GridOnsetStatus,valid=valid,moving=active,duration_ok=duration_ok,
                             review=bool((training or terminal) and
                                         (u.GridOnsetStatus!='supported' or valid!=3500 or not active or not duration_ok))))
    for row in rows:
        row.update(recording_id=rid,arm=roster['arm'],mg_l=roster['dose_mg_l'],schedule=roster['exposure'])
    vals=pd.DataFrame(rows)
    dest=out/'Processed data'/rid/'spaced-cs-windows-grid700.parquet'
    if reuse:
        previous = READ(OLD/'analysis.json')['blocks'].get(f'{rid}/B{k}')
        if previous:
            dest = pr/'Processed data'/rid/dest.name
            require(sha256_file(dest) == previous['windows_sha256'], 'prior window hash')
            require(sha256_file(pr/'Quality checks'/rid/REPORT_NAME) == previous['protocol_report_sha256'],
                    'prior protocol report hash')
    if dest.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(dest),vals)
    else:
        require(dest.is_relative_to(RUN), 'historical write')
        dest.parent.mkdir(parents=True,exist_ok=True)
        staging = dest.with_suffix('.partial')
        vals.to_parquet(staging,compression='zstd',index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(staging),vals)
        staging.rename(dest)
    bound=sha256_file(dest)
    pd.testing.assert_frame_equal(pd.read_parquet(dest),vals)
    blocks={}
    for name,left,right in ([('baseline',10,14)] if k==1 else [('retention_early',1,5),('retention_late',26,30)]):
        rows5=vals.loc[vals.cs.between(left,right)]
        require(len(rows5)==5 and not rows5.paired_us.notna().any(),'crossed schedule')
        w=rows5.log_median_difference.dropna()
        blocks[name]={'defined':int(len(w)),'median':float(w.median()) if len(w)>=3 else None,
                      'unrelated_us':int((rows5.baseline_other_us.gt(0)|rows5.response_other_us.gt(0)).sum())}
    return {'status':'computed; pending eligibility','completed_utc':NOW(),'block':k,'experiment':experiment,
            'source_manifest_sha256':receipt['source_manifest_sha256'],'detector':DETECTOR_SETTINGS['id'],
            'capture_alignment':clock['alignment'],'protocol_report_sha256':sha256_file(pr/'Quality checks'/rid/REPORT_NAME),
            'verified_markers':chain,'windows_path':str(dest),'windows_sha256':bound,'cs_events':len(rows),
            'defined':int(vals.log_median_difference.notna().sum()),'phase_summary':blocks,
            'pulse_qc':pulse_qc,'review_us':[x['us'] for x in pulse_qc if x['review']]}


def select(inventory):
    return {rid: row for rid, row in inventory.items()
            if row['state'] == 'queued for authentication' and not row['holds']
            and (row['dose_mg_l'], row['exposure']) in {(0, 'none'), (5, 'training only')}
            and set(row['blocks']) == {'1', '2'} and rid.startswith('2023')}


def prepare():
    require(Path.cwd().resolve() == PROJECT and RUN.resolve() == RUN, 'unexpected home')
    for p, digest in CHECKPOINT.items():
        require(sha256_file(p) == digest, 'changed checkpoint ' + str(p))
    old = READ(OLD/'manifest.json')
    for path, digest in old['input_sha256'].items():
        if Path(path).name != 'intake.py':
            require(sha256_file(Path(path)) == digest, 'changed input ' + path)
    src = PROJECT/'src/classical_conditioning'
    paths = [Path(__file__), PROJECT/'uv.lock', CAT, *src.rglob('*.py'), *CHECKPOINT]
    hashes = {str(p): sha256_file(p) for p in paths}
    inventory = select(old['inventory'])
    counts = collections.Counter((r['arm'], r['dose_mg_l'], r['worksheet']['sheet'])
                                 for r in inventory.values())
    require(counts == {('delay',0,1):3, ('control',0,1):3, ('delay',0,2):13,
                       ('control',0,2):8, ('delay',5,2):10, ('control',5,2):11}, 'roster')
    queue = READ(ROOT/'queue.json')['entries']
    with CAT.open(encoding='utf-8-sig') as file:
        catalogue = list(csv.DictReader(file, delimiter='\t'))
    columns = dict(camera='Camera paths', tracking='Tail paths', protocol='Stimulus log paths')
    for rid, r in inventory.items():
        key, = r['catalogue_keys']
        fish, = [v for v in catalogue if v['Fish key'] == key]
        for k in (1, 2):
            block = r['blocks'][str(k)]
            entry, = [e for e in queue if e['recording_id'] == rid and e['block'] == k]
            copies = [c for c in entry['candidates'] if c['complete']]
            item = copies[0]
            condition = resolve_condition(experiment_id(k), item['recorded_condition'])
            suffix = 'puromycin' if r['dose_mg_l'] else 'nopuromycin'
            require(condition == f"{r['arm']}spaced{suffix}-{k}", 'assignment mismatch')
            paths = {}
            for kind, col in columns.items():
                source = item['sources'][kind]
                raw, = [Path(p) for p in fish[col].splitlines()
                        if Path(p).parts[1:] == Path(source['path']).parts[1:]]
                require(raw.drive == 'D:' and raw.stat().st_size == source['bytes'], str(raw))
                paths[kind] = str(raw)
            protocol = block['protocol']
            require(not protocol['issues'] and sha256_file(Path(paths['protocol'])) ==
                    protocol['protocol_sha256'], rid + ' protocol')
            block.update(condition_id=condition, raw=paths, name=item['recording_name'],
                         reference={n: z['path'] for n,z in copies[-1]['sources'].items()}
                         if len(copies)>1 else paths)
        r['last_cs_end_to_first_cs_ms'] = (r['blocks']['2']['protocol']['first_cs_ms']
                                            - r['blocks']['1']['protocol']['last_cs_end_ms'])
    return dict(chat=CHAT, inventory=inventory, phases=old['phases'], hashes=hashes,
                method='E only, separate clocks, descriptive measurements pending author eligibility',
                recipe=SOURCE.metric_recipe, detector=DETECTOR_SETTINGS['id'], grid_hz=700,
                margins_ms=[100, 0], min_defined_per_five=3, policy=windows.POLICY,
                command=sys.executable+' -B -u -m scripts.workflows.delay.experiment_e --start',
                interpreter=sys.version, versions={k:version(k) for k in old['versions']})


def authenticate(rid, k, block, previous, notify):
    tag = f'{rid}/B{k}'
    project = RUN/'cases'/rid/f'block-{k}'
    require(project.resolve() == project, 'unexpected case location')
    paths = {kind:Path(p) for kind,p in block['raw'].items()}
    prior = previous.get(tag)
    if prior:
        old = OLD/'cases'/rid/f'block-{k}'
        require(Path(prior['project']) == old and prior['status']=='intake authenticated', tag)
        receipt = marker(old, rid, 'source_manifest.json')
        require(sha256_file(receipt) == prior['source_manifest_sha256'], tag)
        notify('checking prior intake against raw sources')
        require(all(sha256_file(p) == prior['hashes'][n] for n,p in paths.items()), tag)
        if tag != '20231116_04/B2':
            return prior
        # The fourth in-scope block has intake only. Copy verified input bytes
        # so all its new stages are published under the new version.
        load_and_verify_source_manifest(old, rid)
        doc = READ(receipt)
        target = marker(project, rid, 'source_manifest.json')
        if not target.exists():
            for artifact in doc['artifacts'].values():
                source = Path(artifact['path'])
                dest = project/'Processed data'/rid/source.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    shutil.copyfile(source, dest)
                require(sha256_file(dest) == artifact['sha256'], 'intake copy changed')
                artifact['path'] = str(dest)
            doc['parent_receipt'] = prior
            target.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(target, doc)
        expected = prior['hashes']
    else:
        notify('checking reference triplet')
        expected = {n:sha256_file(Path(p)) for n,p in block['reference'].items()}
        require(expected['protocol'] == block['protocol']['protocol_sha256'], 'protocol changed')
        if not marker(project, rid, 'source_manifest.json').exists():
            notify('raw intake')
            intake_recording(paths['protocol'].parent, project, recording_id=rid,
                             sources=RecordingSources(block['name'], rid, **paths),
                             expected_source_sha256=expected)
        else:
            require(all(sha256_file(p) == expected[n] for n,p in paths.items()), tag)
    name, _, _ = load_and_verify_source_manifest(project, rid)
    target = marker(project, rid, 'source_manifest.json')
    hashes = {n:f['sha256'] for n,f in READ(target)['sources'].items()}
    require(hashes == expected and name == block['name'], 'source identity')
    return dict(project=str(project), hashes=hashes, source_manifest_sha256=sha256_file(target),
                status='intake authenticated', finished_utc=NOW())


def process(pin):
    pin = json.loads(json.dumps(pin))
    if INTAKE.exists():
        require(READ(INTAKE)['inputs'] == pin, 'changed producer or roster')
    else:
        rev = subprocess.check_output(['git','-c','core.fsmonitor=false','rev-parse','HEAD'],
                                      text=True).strip()
        write_json_atomic(INTAKE, dict(chat=CHAT, inputs=pin, revision=rev, created_utc=NOW()))
    digest = sha256_file(INTAKE)
    ledger = READ(SAVE) if SAVE.exists() else dict(
        chat=CHAT, started_utc=NOW(), manifest_sha256=digest, records={}, blocks={}, fish={}, attempts=[])
    require(ledger['manifest_sha256'] == digest, 'changed manifest')
    ledger.update(process=os.getpid(), status='running')
    ledger['attempts'].append(dict(pid=os.getpid(), started_utc=NOW(), command=pin['command']))
    previous = READ(OLD/'manifest.json')['records']

    def commit():
        ledger['updated_utc'] = NOW()
        write_json_atomic(SAVE, ledger)

    def notify(label):
        ledger['active'] = tag+' '+label
        print(NOW(), ledger['active'], flush=True)
        commit()

    commit()
    try:
        for rid, row in sorted(pin['inventory'].items()):
            for k in (1, 2):
                tag = f'{rid}/B{k}'
                if tag in ledger['blocks']:
                    out = ledger['blocks'][tag]
                    require(sha256_file(Path(out['windows_path'])) == out['windows_sha256'], tag)
                    continue
                require(sha256_file(INTAKE) == digest, 'changed manifest')
                notify('verifying')
                rec = authenticate(rid, k, row['blocks'][str(k)], previous, notify)
                ledger['records'][tag] = rec
                notify('checking protocol and measurement stages')
                result = block_result(rid, k, row, rec, notify)
                ledger['blocks'][tag] = result
                if k == 2:
                    first = ledger['blocks'][rid+'/B1']
                    ledger['fish'][rid] = dict(
                        role=row['arm'], mg_l=row['dose_mg_l'], exposure=row['exposure'],
                        worksheet=row['worksheet'], decision='pending author review',
                        phase_summary=first['phase_summary'] | result['phase_summary'],
                        pending_us={'1':first['review_us'], '2':result['review_us']})
                ledger['active'] = None
                print(NOW(), tag, result['status'], flush=True)
                commit()
        ledger.update(status='measurements complete, eligibility pending', completed_utc=NOW())
        commit()
    except Exception:
        ledger.update(status='stopped for review')
        ledger['attempts'][-1].update(error=traceback.format_exc(), stopped_utc=NOW())
        commit()
        raise


def main():
    if sys.argv[1:] not in (['--check'], ['--start']):
        raise SystemExit('Specify --check or --start')
    pin = prepare()
    print('E candidates', len(pin['inventory']), flush=True)
    if sys.argv[1] == '--start':
        import msvcrt
        require_writable_storage(RUN)
        RUN.mkdir(exist_ok=True)
        with (RUN/'worker.lock').open('a+b') as handle:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            process(pin)


if __name__ == '__main__':
    main()

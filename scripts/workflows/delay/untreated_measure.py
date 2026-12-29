"""D and G only. Adapt experiment E's event-window producer to separate physical clocks.

Each single-threaded worker installs a block-local session specification for the
duration of capture preprocessing. No modification of the pinned E source tree.
"""
from pathlib import Path
import os,sys,json,time,traceback
from contextlib import contextmanager
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import numpy as np
import pandas as pd
import pyarrow as pa
from classical_conditioning.ingestion import protocol_verification as verification
from classical_conditioning.config import experiments
from classical_conditioning.config.spaced_delay import spec_for, map_cue
from classical_conditioning.artifacts import sha256_file, write_json_atomic, load_and_verify_source_manifest
from scripts.workflows.delay.untreated_intake import (ROOT, PROJECT, CHAT, NOW, READ, project, screen,
    verified, need as require, schedule, condition_from_recording_name)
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

SOURCE = resolve_candidate_metric_source(metric_recipe=engine.METRIC_RECIPE_ID)
REPORT_NAME = verification.REPORT_NAME


@contextmanager
def session(row,k):
    """Apply only the schedule for this recording, including logged late July control timing."""
    g,arm = row['group'],row['arm']
    b = row['blocks'][str(k)]
    token = b['condition']
    expected = b['review']
    stem = f'long-term-{g}-{arm}-B{k}'
    template = spec_for(k)
    prototype = next(c for c in template.conditions if c.condition_id==f'{arm}spacednopuromycin-{k}')
    cond=replace(prototype,condition_id=token,source_name=token,display_name=arm.title(),
                 us_latency_s=(9.,)*len(expected['pairs']))
    spec=replace(template,experiment_id=stem,conditions=(cond,),expected_cs_count=expected['cs'],
                 expected_us_count=expected['us'],analysis_trials=tuple(
                     t for t in template.analysis_trials if k==1 or t.trial_number<=30))
    original=verification.evaluate_protocol
    def audit(protocol,recording_name,*,experiment_name=None,acquisition_bounds_ms=None):
        if experiment_name!=stem:
            return original(protocol,recording_name,experiment_name=experiment_name,
                            acquisition_bounds_ms=acquisition_bounds_ms)
        require(recording_name==b['name'] and condition_from_recording_name(recording_name)==token,stem)
        require(acquisition_bounds_ms is not None, 'no camera bounds')
        table=protocol.sort_values('SourceOrder' if 'SourceOrder' in protocol else 'Beg',kind='stable')
        events=[]
        for i,event in enumerate(table.itertuples(),1):
            require(event.Type in ('Cycle','Reinforcer') and int(event.Beg)==event.Beg
                    and int(event.End)==event.End and acquisition_bounds_ms[0]<=event.Beg
                    and event.End<=acquisition_bounds_ms[1],('unsupported stimulus',i))
            events.append(dict(type='CS' if event.Type=='Cycle' else 'US',source_row=i,
                               Beg=int(event.Beg),End=int(event.End)))
        cs,us=[[(e['Beg'],e['End']) for e in events if e['type']==kind] for kind in ['CS','US']]
        require(screen(cs,us,g,arm,k)==expected,'changed event map')
        findings=[]
        for j,(a,z) in enumerate(us,1):
            terminal=(k==2 and g=='D' and j==44)
            if (z-a<=475 if terminal else abs(z-a-(50 if k==1 and j<=18 else 100))>25):
                findings.append(dict(code='us_pulse_duration',us=j,ms=z-a))
        return dict(schema_version=1,artifact_kind='protocol-verification',recording_name=recording_name,
                    filename_token=token,experiment=stem,resolved_experiment=stem,condition_id=token,
                    block=k,expected_pairs=expected['pairs'],review=expected,events=events,
                    status='warn' if findings else 'pass',findings=findings,
                    block_evaluator_sha256=sha256_file(Path(__file__)))
    require(stem not in experiments._EXPERIMENTS,'session collision')
    experiments._EXPERIMENTS[stem]=spec
    verification.evaluate_protocol=audit
    try:
        yield stem
    finally:
        verification.evaluate_protocol=original
        del experiments._EXPERIMENTS[stem]


def marker(pr,rid,suffix):
    return pr/'Metadata'/f'{rid}_{suffix}'


def window_rows(protocol, grid, block, role, experiment, reviewed):
    ids, values, epoch = grid
    events=protocol.sort_values("SourceOrder" if "SourceOrder" in protocol else "Beg",kind="stable")
    cues=list(events[events.Type.eq("Cycle")].itertuples(index=False))
    us=list(events[events.Type.eq("Reinforcer")].itertuples(index=False))
    shocks=windows.pulse_bounds(us)
    paired=schedule(experiment,role,block)
    require((len(cues),len(us))==(reviewed['cs'],reviewed['us']),"block counts")
    require({str(k):v for k,v in paired.items()}==reviewed['pairs'],"unreviewed map")
    rows=[]
    for n,cue in enumerate(cues,1):
        if block==2 and n>30:break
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


def measure(rid,k,roster,receipt,experiment,notify):
    pr=project(rid,k)
    src=marker(pr,rid,'source_manifest.json')
    require(sha256_file(src)==receipt['receipt'],'intake receipt changed')
    name,artifacts,_=load_and_verify_source_manifest(pr,rid)
    config=roster['blocks'][str(k)]
    require(receipt['raw']['protocol']==config['protocol_sha'] and name==config['name'],'raw identity')
    log=config['review']
    report=verification.verify_recording_protocol(pr,rid,experiment_name=experiment,emit_warnings=False)
    require(report['condition_id']==config['condition'] and report['expected_pairs']==log['pairs'],'event evidence')
    chain={}
    def stage(label,m,build,check):
        if not m.exists():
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
    rows=window_rows(protocol,grid,k,roster['arm'],roster['group'],log)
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
        training=(19<=j<=64 if k==1 else 16<=j<=(43 if roster['group']=='D' else 52))
        terminal=k==2 and j==44 and roster['group']=='D'
        valid=int(supported[sl].sum());active=int(motion[sl].sum())
        duration_ok=length>475 if terminal else abs(length-(50 if k==1 and j<=18 else 100))<=25
        pulse_qc.append(dict(us=j,training=training,terminal=terminal,duration_ms=length,
                             status=u.GridOnsetStatus,valid=valid,moving=active,duration_ok=duration_ok,
                             review=bool((training or terminal) and
                                         (u.GridOnsetStatus!='supported' or valid!=3500 or not active or not duration_ok))))
    for row in rows:
        row.update(recording_id=rid,arm=roster['arm'],cohort=roster['group'],mg_l=0,schedule='none')
    vals=pd.DataFrame(rows)
    dest=folder/'spaced-cs-windows-grid700.parquet'
    if dest.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(dest),vals)
    else:
        staging=dest.with_suffix('.partial')
        vals.to_parquet(staging,compression='zstd',index=False)
        pd.testing.assert_frame_equal(pd.read_parquet(staging),vals)
        staging.rename(dest)
    # Derive one-second bins directly on the same aligned samples.
    visible=vals[vals.phase.ne('startup')]
    keep=grid[1]>0
    ids=grid[0][keep]
    logs=np.log(grid[1][keep])
    cells=np.full((len(visible),40),np.nan)
    counts=np.zeros(cells.shape,dtype=np.int32)
    for i,cue in enumerate(visible.itertuples()):
        if pd.notna(cue.missing):continue
        onset=int(cue.logged_beg_ms)
        edges=np.searchsorted(ids,windows.grid_edges(epoch,range(onset-20000,onset+20001,1000)))
        counts[i]=np.diff(edges)
        for j,(a,z) in enumerate(zip(edges,edges[1:])):
            if z>a:cells[i,j]=np.median(logs[a:z])
    bins=folder/'spaced-one-second-bins.npz'
    if not bins.exists():
        with bins.open('xb') as f:np.savez_compressed(f,logs=cells,counts=counts)
    with np.load(bins) as data:
        np.testing.assert_equal(data['logs'],cells)
        np.testing.assert_equal(data['counts'],counts)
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
            'source_manifest_sha256':receipt['receipt'],'detector':DETECTOR_SETTINGS['id'],
            'capture_alignment':clock['alignment'],'protocol_report_sha256':sha256_file(pr/'Quality checks'/rid/REPORT_NAME),
            'bins_path':str(bins),'bins_sha256':sha256_file(bins),'verified_markers':chain,'windows_path':str(dest),'windows_sha256':bound,'cs_events':len(rows),
            'defined':int(vals.log_median_difference.notna().sum()),'phase_summary':blocks,
            'pulse_qc':pulse_qc,'review_us':[x['us'] for x in pulse_qc if x['review']]}



def worker(tag,row,receipt):
    pa.set_cpu_count(2)
    rid,key=tag.split('/B')
    k=int(key)
    def notify(s):
        print(NOW(),tag,s,flush=True)
    notify('verifying')
    with session(row,k) as exp:
        return measure(rid,k,row,receipt,exp,notify)


def main():
    roster=verified()
    ledger=ROOT/'analysis.json'
    pin=sha256_file(ROOT/'manifest.json')
    code=sha256_file(Path(__file__))
    state=READ(ledger) if ledger.exists() else dict(chat=CHAT,pin=pin,producer=code,blocks={},attempts=[])
    require(state['pin']==pin and state['producer']==code,'different producer or pin')
    for tag,b in state['blocks'].items():
        require(sha256_file(Path(b['windows_path']))==b['windows_sha256'] and
                sha256_file(Path(b['bins_path']))==b['bins_sha256'],tag)
    state.update(status='running',pid=os.getpid(),errors={})
    state['attempts'].append(dict(pid=os.getpid(),start=NOW(),command='python -B -u -m scripts.workflows.delay.untreated_measure'))
    pending={}
    def publish():
        state.update(active=list(pending.values()),updated=NOW())
        write_json_atomic(ledger,state)
    publish()
    with ProcessPoolExecutor(max_workers=2) as pool:
        while True:
            intake=[READ(ROOT/f'intake-{g}.json') for g in 'DG']
            require(all(x['pin']==pin for x in intake),'intake mismatch')
            available=sorted([(v['utc'],tag,v) for x in intake for tag,v in x['completed'].items()
                       if tag not in state['blocks'] and tag not in state['errors'] and tag not in pending.values()])
            while available and len(pending)<2 and len(state['errors'])<3:
                _,tag,v=available.pop(0)
                pending[pool.submit(worker,tag,roster[tag.split('/')[0]],v)]=tag
                publish()
            if not pending:
                if all(x['status']!='running' for x in intake) or len(state['errors'])>=3:break
                time.sleep(8)
                continue
            done,_=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
            for future in done:
                tag=pending.pop(future)
                try:
                    state['blocks'][tag]=future.result()
                    print(NOW(),tag,'verified',len(state['blocks']),flush=True)
                except Exception:
                    state['errors'][tag]=traceback.format_exc()
                    print(NOW(),tag,state['errors'][tag],flush=True)
                publish()
    state['status']='measurements complete, eligibility pending' if len(state['blocks'])==44 else 'review'
    publish()


if __name__=='__main__':
    import msvcrt
    with (ROOT/'measurement.lock').open('a+b') as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        main()

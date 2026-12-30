"""Verify Figure 3 cohorts and per-cue measurements before any model sees them.

The caller enforces the Delay lock before requesting Trace. No historical fitted
curve, threshold, reviewer judgement or learner call enters the trial table.
"""
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.paper.figure_03 import walk_population as P

b, g, v = P.b, P.g, P.v
DELAY = '02972cba7ea40d8efacb5c5ed8918c9d6d1a28cf4e4f716d742b23d93afc8602'
TRACE = '37d4a9dcf381d16ac9b386bc60e55f7edac442b13aa9b8cdaa45a863488d551d'
STRICT = '426931d0b514ddffd031176c6853c7b45d86e1c03333c2be455ffae8d5d41d80'
CATALOG = g.DB / 'fish-experiment-memberships-20261230-v04'
CATALOG_SHA = 'acf2f7aa627125259c7e353314552c2047db9bc126fae6a2f869a15927c0c067'
IDENTITY = ['fish', 'label', 'condition', 'series', 'day', 'schedule', 'Fish key']
FINGERPRINTS = ['protocol_sha256', 'tracking_sha256', 'camera_sha256', 'receipt_sha256']
AUDIT = IDENTITY + ['scope', 'reason', 'whole_fish_decision'] + FINGERPRINTS


def _records(frame):
    return json.loads(frame.to_json(orient='records'))


@contextmanager
def _catalogue():
    """Use a fixed catalogue in the serial loader. Keep all project gate checks."""
    original = g.CATALOG, g.CATALOG_SHA
    try:
        g.CATALOG, g.CATALOG_SHA = CATALOG, CATALOG_SHA
        yield
        if max(g.DB.glob('fish-experiment-memberships-*/')) != CATALOG:
            raise ValueError('Catalogue changed during verification')
    finally:
        g.CATALOG, g.CATALOG_SHA = original


def _source(log, path, digest):
    record = v.get(b.bind(log, path, digest))
    if (record['status'] != 'complete' or record['revision'] != path.parent.name
            or record['elapsed_end'] <= record['started_utc']):
        raise ValueError(f'Incomplete source {path}')
    for name, sha in record['source_sha256'].items():
        src = Path(name)
        if src == Path(g.__file__):
            # Catalogue version advanced. Only the two pins may have changed.
            def unpin(p):
                return [s for s in p.read_text(encoding='utf8').splitlines()
                        if not s.startswith(('CATALOG = ', 'CATALOG_SHA = '))]
            if hashlib.sha256(src.read_bytes()).hexdigest() != sha:
                archived = b.bind(log, path.parent / src.name, sha)
                if unpin(archived) != unpin(src):
                    raise ValueError('Changed population gate')
        else:
            b.bind(log, src, sha)
    return record


def _check_audit(rows, path, digest, log, columns=AUDIT):
    saved = pd.read_csv(b.bind(log, path, digest), dtype=str, keep_default_na=False,
                        usecols=columns)
    def keyed(t):
        return t[columns].fillna('').astype(str).set_index('fish', verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(keyed(rows), keyed(saved))


def _check_slots(inventory, trials):
    """Keep gaps on the real schedule and allow observations only from checked fish."""
    for key in ('fish', 'label', 'Fish key'):
        if (not inventory[key].is_unique or inventory[key].isna().any()
                or inventory[key].eq('').any()):
            raise ValueError(f'Invalid {key}')
    if inventory.eligible.isna().any() or inventory.eligible.dtype != bool:
        raise ValueError('Missing or ambiguous eligibility')
    eligible = inventory.loc[inventory.eligible, IDENTITY].set_index('fish').sort_index()
    expected = pd.MultiIndex.from_product([eligible.index, range(5, 95)], names=['fish', 'trial'])
    if not pd.MultiIndex.from_frame(trials[['fish', 'trial']]).equals(expected):
        raise ValueError('Need CS 5–94 once per eligible fish, including gaps')
    for col in eligible:
        if not trials.fish.map(eligible[col]).eq(trials[col]).all():
            raise ValueError(f'Conflicting {col}')
    for phase, (lo, hi) in b.saved.STAGES.items():
        if not trials.trial.between(lo, hi).equals(trials.phase.eq(phase)):
            raise ValueError('Incorrect phase')
    use, error = b.saved.r.mask(trials)
    if (not use.equals(trials.use) or not error.equals(trials.error)
            or not trials.reason.eq('used').equals(trials.use.notna())
            or not trials.use.notna().equals(trials.error.notna())
            or not np.isfinite(trials[['use', 'error']].dropna()).all().all()
            or trials.error.lt(0).any()):
        raise ValueError('Changed measurement or screen')


def _delay(log):
    m = _source(log, P.DATA / 'manifest.json', DELAY)
    sheet, _, obs, _ = b.review(log)
    inventory = sheet.reset_index()
    inventory['eligible'] = inventory.scope.eq(b.STANDARD)
    _check_audit(inventory, P.DATA / 'inventory.csv', m['files']['inventory.csv'], log)
    rows = P.Pool(sheet, 'Comparable').rows
    data = b.saved.measurements(rows, obs, log).reset_index(level='fish').reset_index(drop=True)
    trials = data.merge(rows.reset_index(), on='fish', validate='many_to_one')
    # Validate the measurements against the pinned full-population run without
    # importing any of its model outputs, including singleton decisions.
    saved = pd.read_csv(b.bind(log, P.DATA / 'trials.csv', m['files']['trials.csv']),
                        usecols=trials.columns)
    def ordered(t):
        return (t[trials.columns].astype({'day': str, 'series': int})
                .sort_values(['fish', 'trial']).reset_index(drop=True))
    pd.testing.assert_frame_equal(ordered(trials), ordered(saved), check_dtype=False,
                                  check_exact=False, rtol=1e-10, atol=1e-11)
    return inventory, trials, {'source': P.RUN, 'source_manifest_sha256': DELAY,
                               'checked_against_saved_slots': len(saved)}


def _trace_scope(sheet):
    """Keep the original display IDs. Partial reinforcement has a separate audit."""
    sheet = sheet.reset_index()
    if not sheet.arm.isin(['Control', 'Full', 'Partial']).all():
        raise ValueError('Unexpected Trace schedule arm')
    if not sheet.scope.isin(['Screen', 'Technical hold', 'Unmatched shocks']).all():
        raise ValueError('Unknown Trace screening decision')
    partial = sheet.arm.eq('Partial')
    excluded = sheet.loc[partial, AUDIT + ['arm', 'stratum']].copy()
    excluded['exclusion'] = 'Partial reinforcement'
    inventory = sheet.loc[~partial].reset_index(drop=True)
    inventory['day'] = inventory.day.astype(int)
    inventory['eligible'] = inventory.scope.eq('Screen')
    pairs = inventory['Matched pairs by block'].astype(int)
    if (not inventory.arm.eq('Control').equals(inventory.condition.eq('Control'))
            or not pairs.eq(inventory.arm.map({'Control': 0, 'Full': 46})).all()
            or not inventory.loc[inventory.eligible, 'US count by block'].astype(int).eq(79).all()):
        raise ValueError('Incompatible reinforcement or shock schedule')
    return inventory, excluded


def _overlap(delay, trace):
    """Check acquisition identity and aliases across audits, before model-specific support."""
    details = {}
    for key in ('fish', 'Fish key', 'tracking_sha256', 'camera_sha256'):
        fields = ['fish', 'label', 'condition', 'eligible']
        if key != 'fish':
            fields.append(key)
        used = delay.loc[delay[key].fillna('').ne(''), fields]
        pairs = used.merge(trace[fields], on=key, suffixes=('_delay', '_trace'))
        pairs['both_eligible'] = pairs.eligible_delay & pairs.eligible_trace
        details[key] = _records(pairs)
    details['shared_days'] = sorted(set(delay.day.astype(str)) & set(trace.day.astype(str)))
    ten = trace.loc[trace.shared, ['fish', 'label', 'condition', 'eligible', 'scope']]
    details['also_assigned_10s'] = _records(ten)
    details['previous_figure2_ids'] = sorted(trace.loc[trace.figure2, 'fish'].tolist())
    return details


def _ledger_check(trials, ledger):
    """Compare every applicable cue, including gaps, against the event-window ledger."""
    check = ledger[ledger.fish_id.isin(trials.fish)].sort_values(['fish_id', 'acquisition_cs'])
    sub = trials[trials.fish.isin(check.fish_id)]
    if sub.empty or sub.fish.tolist() != check.fish_id.tolist():
        raise ValueError('Mismatched 3 s event ledger')
    fields = [('trial', 'acquisition_cs'), ('cue_ms', 'cue_ms'),
              ('endpoint_ms_from_cue', 'endpoint_ms_from_cue'),
              ('contrast', 'response_minus_baseline_log_median'), ('paired_us', 'paired_us')]
    for side in ('baseline_', 'response_'):
        fields.extend((side+i, side+j) for i, j in [
            ('valid', 'detector_valid_samples'), ('moving', 'moving_samples'),
            ('positive', 'positive_samples'), ('median', 'log_median')])
        if sub[side+'overlap'].ne('').tolist() != check[side+'unrelated_us_ids'].ne('').tolist():
            raise ValueError('Unexpected shock overlap')
    for lhs, rhs in fields:
        np.testing.assert_allclose(sub[lhs], pd.to_numeric(check[rhs]), rtol=0, atol=1e-11,
                                   equal_nan=True)
    return len(check)


def _trace(log):
    # Import the Trace path only when the caller has locked Delay.
    from scripts.paper.figure_03 import trace_walk_inputs as I, trace_walk as W

    m = _source(log, I.DATA / 'measurements.json', TRACE)
    strict = _source(log, I.DATA / 'manifest.json', STRICT)
    if (strict['files']['measurements.json'] != TRACE or m['slots'] != 18270
            or m['verified_against_ledger'] != 17280 or I.PIN != DELAY):
        raise ValueError('Inconsistent Strict late measurement lineage')
    for name, digest in m['files'].items():
        if strict['files'][name] != digest:
            raise ValueError('Different Strict late observations')
        b.bind(log, I.DATA / name, digest)
    ledger = I.sources(log)
    q, proc, sheet, _ = I.inventory(log)
    I.historical(sheet, log)
    for fish, r in q.iterrows():
        events = I.protocol(fish, r, sheet, log)
        if events:
            sheet.at[fish, 'execution'], _ = I.verify_case(fish, r, proc.loc[fish], log, events[1])
    _check_audit(sheet.reset_index(), I.DATA / 'inventory.csv', m['files']['inventory.csv'],
                 log, AUDIT + ['arm', 'stratum', 'shared', 'figure2', 'historical', 'batch'])
    inventory, partial = _trace_scope(sheet)
    delay = v.get(b.bind(log, P.DATA / 'manifest.json', DELAY))
    earlier = pd.read_csv(b.bind(log, P.DATA / 'inventory.csv', delay['files']['inventory.csv']),
                          usecols=AUDIT, keep_default_na=False)
    earlier['eligible'] = earlier.scope.eq(b.STANDARD)
    overlap = _overlap(earlier, inventory)
    targets = inventory.loc[inventory.eligible, IDENTITY + ['batch']]
    trials = pd.read_parquet(I.DATA / 'observations.parquet',
                             filters=[('fish', 'in', targets.fish.tolist())])
    trials = trials.sort_values(['fish', 'trial']).reset_index(drop=True)
    W.cue_support(log, sheet, trials)
    checked = _ledger_check(trials, ledger)
    trials = trials.merge(targets, on='fish', validate='many_to_one')
    return inventory, trials, {'source': I.RUN, 'source_manifest_sha256': STRICT,
                               'measurements_sha256': TRACE, 'checked_against_ledger': checked,
                               'outside_scope': _records(partial), 'overlap': overlap,
                               'delay_manifest_sha256': DELAY}


def load(assay):
    """Return all scoped records, eligible cue slots and a JSON-compatible audit."""
    if not __debug__:
        raise RuntimeError('Project input validators require assertions')
    log = {}
    with _catalogue():
        if assay == 'delay':
            inventory, trials, provenance = _delay(log)
        elif assay == 'trace':
            inventory, trials, provenance = _trace(log)
        else:
            raise ValueError('Expected delay or trace')
    trials = trials.sort_values(['fish', 'trial']).reset_index(drop=True)
    _check_slots(inventory, trials)
    provenance.update(assay=assay, catalogue=CATALOG.name, catalogue_sha256=CATALOG_SHA,
                      input_sha256=log, reader_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      gate_sha256=hashlib.sha256(Path(g.__file__).read_bytes()).hexdigest(),
                      scope_counts=_records(inventory.groupby(['condition', 'scope']).size()
                                            .reset_index(name='n')),
                      exclusions=_records(inventory.loc[~inventory.eligible, AUDIT]),
                      slots=len(trials), slot_reasons=trials.reason.value_counts().to_dict())
    return inventory, trials, provenance

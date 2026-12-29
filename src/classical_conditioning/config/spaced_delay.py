"""Delay spaced conditioning: two independent recordings with one historical arm.

Only the timebase/measurement route consumes these specifications. A 94-CS
single-session outcome runner cannot supply repeated-session US pairs.
"""
from __future__ import annotations

from .experiments import condition_aliases
from .domain import Alignment, ConditionRole, ConditionSpec, ExperimentSpec, Paradigm, Phase, TimeWindow, TrialSpec
from .protocols import VERIFICATION_POLICY
from classical_conditioning.exceptions import ConfigurationError


# The assignment follows the fish across blocks, even when exposure ended after training.
_DOSE_TOKENS = ((0, "nopuromycin"), (5, "puromycin"))
ASSIGNED_DOSE_MG_L = {
    f"{arm}spaced{suffix}-{block}": dose
    for arm in ("control", "delay")
    for block in (1, 2)
    for dose, suffix in _DOSE_TOKENS
}


def experiment_id(block):
    if type(block) is not int or block not in (1, 2):
        raise ConfigurationError("Spaced Delay requires a physical block number")
    return f"delaySpacedPuromycin5mg-{block}"


def map_cue(block, trial):
    if block == 1 and 1 <= trial <= 64:
        return "startup" if trial <= 4 else "baseline" if trial <= 14 else "training"
    if block == 2 and 1 <= trial <= 60:
        return "retention" if trial <= 30 else "retraining"
    raise ConfigurationError("Outside reviewed spaced Delay cue schedule")


def pairs(block, trained):
    if block == 1 and not trained:
        return {}
    if block == 1:
        cues = [n for n in range(15, 65) if n not in (30, 39, 50, 59)]
        return dict(zip(cues, range(19, 65), strict=True))
    if block == 2:
        # Acquisition controls are also paired during the second block's retraining.
        return dict(zip([n for n in range(31, 61) if n not in (41, 55)], range(16, 44), strict=True))
    raise ConfigurationError("Unreviewed block")


def spec_for(block):
    n, m = (64, 64) if block == 1 else (60, 44)
    specs = []
    for arm, role, color in (("delay", ConditionRole.CONDITIONED, (236, 0, 140)),
                             ("control", ConditionRole.CONTROL, (0, 174, 239))):
        for mg_l, suffix in _DOSE_TOKENS:
            name = f"{arm}spaced{suffix}-{block}"
            specs.append(ConditionSpec(name, f"{arm.title()} {mg_l} mg/L", name, role, color,
                                       us_latency_s=(9.,)*len(pairs(block, arm == "delay"))))
    trials = []
    for i in range(5 if block == 1 else 1, n+1):
        phase = map_cue(block, i)
        category = {"training": Phase.TRAIN, "baseline": Phase.PRE,
                    "retention": Phase.TEST, "retraining": Phase.TRAIN}[phase]
        number = (i - (5 if block == 1 else 1)) // 10 + 1
        trials.append(TrialSpec(Alignment.CS, i, category, number, f"{phase} {number}",
                                catch=phase in ("training", "retraining") and i not in pairs(block, True)))
    return ExperimentSpec(experiment_id(block), Paradigm.DELAY, tuple(specs), tuple(trials),
                          n, m, 10., TimeWindow(0., 9.))


SPECS = {experiment_id(n):spec_for(n) for n in (1,2)}


def audit(protocol, name, token, experiment, bounds):
    """Check each actual block separately; do not infer assignment from timing."""
    import pandas as pd

    cfg = SPECS[experiment]
    block = int(experiment[-1])
    condition_id = condition_aliases(experiment).get((token or "").strip().lower())
    cond = next((c for c in cfg.conditions if c.condition_id == condition_id), None)
    events = protocol.copy().reset_index(drop=True)
    events["source_row"] = range(1,len(events)+1)
    if not {"Type", "Beg", "End"}.issubset(events.columns):
        raise ValueError("Protocol requires Type, Beg, End columns")
    warnings = []
    def flag(code, **details):
        warnings.append(dict(code=code, **details))

    for column in ("Beg", "End"):
        values = pd.to_numeric(events[column], errors="coerce")
        valid = values.mod(1).eq(0).fillna(False)
        if not valid.all():
            flag("invalid_timestamps", column=column,
                 rows=events.loc[~valid, "source_row"].tolist())
        events[column] = values.where(valid)
    events = events.dropna(subset=["Beg", "End"])
    events = events.sort_values("SourceOrder" if "SourceOrder" in events else "Beg",kind="stable")
    cues = list(events[events.Type.eq("Cycle")].itertuples())
    us = list(events[events.Type.eq("Reinforcer")].itertuples())
    if not token:
        flag("unrecognized_filename", recording_name=name)
    if not cond:
        flag("filename_experiment_mismatch")
    if len(cues)+len(us)!=len(events) or any(row.End<=row.Beg for row in cues+us):
        flag("invalid_event")
    if (len(cues),len(us))!=(cfg.expected_cs_count,cfg.expected_us_count):
        flag("event_count_mismatch")
    if bounds and any(v.Beg<bounds[0] or v.End>bounds[1] for v in cues+us):
        flag("outside_acquisition")
    for group in (cues,us):
        if any(j.Beg<i.End for i,j in zip(group,group[1:])):
            flag("overlap_or_out_of_order")
    if not cues or sum(x.Beg<cues[0].Beg for x in us)!=4:
        flag("priming_count")
    policy=VERIFICATION_POLICY
    for i,cue in enumerate(cues,1):
        if abs(cue.End-cue.Beg-10000)>policy.timing_tolerance_ms:
            flag("cs_duration",cs=i)
    expected=pairs(block, bool(cond and cond.role is ConditionRole.CONDITIONED))
    if block == 1 and cond and cond.role is ConditionRole.CONTROL:
        training = pairs(1, True)
        if all(cs <= len(cues) and pulse <= len(us)
               and abs(us[pulse-1].Beg-cues[cs-1].End+1000) <= policy.timing_tolerance_ms
               for cs, pulse in training.items()):
            flag("control_has_fixed_pairing")
    for j,u in enumerate(us,1):
        duration=int(u.End-u.Beg)
        if block==2 and j==44:
            if duration<=policy.terminal_min_exclusive_ms:
                flag("terminal_check_duration",us=j,ms=duration)
        elif abs(duration-(50 if block==1 and j<=18 else 100))>policy.pulse_duration_tolerance_ms:
            flag("us_pulse_duration",us=j,ms=duration)
    for cs,pulse in expected.items():
        if cs>len(cues) or pulse>len(us) or abs(us[pulse-1].Beg-cues[cs-1].End+1000)>policy.timing_tolerance_ms:
            flag("unresolved_paired_us_gap",cs=cs,us=pulse)
    return dict(schema_version=1,artifact_kind="protocol-verification",recording_name=name,
                filename_token=token,experiment=experiment,resolved_experiment=experiment,
                condition_id=cond.condition_id if cond else None,
                observed_schedule="spaced Delay / explicit block schedule",context_status="configured",
                status="warn" if warnings else "pass",findings=warnings,
                counts={"CS":len(cues),"US":len(us)},block=block,expected_pairs=expected,
                phases={str(i):map_cue(block,i) for i in range(1,cfg.expected_cs_count+1)},
                events=[dict(type=t,event_number=j,source_row=int(e.source_row),Beg=int(e.Beg),End=int(e.End))
                        for t,seq in (("CS",cues),("US",us)) for j,e in enumerate(seq,1)])

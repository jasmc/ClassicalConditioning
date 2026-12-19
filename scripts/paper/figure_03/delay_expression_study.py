"""Publish the editable Delay comparison and offline study from the reconciled run."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from classical_conditioning.external_artifacts import relocated_external_directory
from scripts.paper.figure_03.delay_expression_summary import authenticate, digest
from scripts.paper.figure_03.delay_study_profiles import profile_html


def md_table(headers, rows):
    def line(r):
        return "| " + " | ".join(str(x).replace("|", " / ") for x in r) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(r) for r in rows)])


def link(label, path):
    return f"[{label}](<{relocated_external_directory(path).resolve().as_uri()}>)"


def counted(g, field):
    return f"{int(g[field].sum())}/{int(g.repeat_assessable.sum())}"


def manuscript(run, training, repo):
    fish = pd.read_csv(run / "fish.csv")
    fractions = pd.read_csv(run / "fractions.csv")
    days = pd.read_csv(run / "day-deletion-fractions.csv")
    original = pd.read_csv(run / "pilot-summary.csv")
    sim = pd.read_csv(run / "joint-simulation.csv")
    sensitivity = pd.read_csv(run / "test-sensitivity.csv")
    earlier = run.parent
    title = "# Which Delay fish express cue-related vigor suppression?"
    blocks = [title, """The operational rule identifies fish that repeatedly reduce bout vigor during the first five unreinforced Test cues. The second fraction asks how many of those fish also suppressed vigor during post-pairing training.

## What the two fractions say

Both arms face the same Test and pre-shock training rules. The first two columns of fractions count flags among assessable fish. The final two retain every acquisition in the inventory. All fractions are exploratory."""]
    primary = fractions[fractions.rule.isin(["Repeated Test", "Repeated Test + training blocks"])]
    headline = []
    for series in ("All", "2022", "2024"):
        for arm in ("Delay", "Control"):
            part = primary.loc[primary.series.eq(series) & primary.condition.eq(arm)].set_index("rule")
            phase = [part.loc[k] for k in ("Repeated Test", "Repeated Test + training blocks")]
            headline.append([series, arm,
                *[f"{r.flagged}/{r.assessable}" if r.assessable else "Unassessable" for r in phase],
                *[f"{r.flagged}/{r.inventory}" for r in phase]])
    blocks.append(md_table(["Series","Arm","Test / assessable","Both / assessable",
                            "Test / inventory","Both / inventory"],headline))
    observed = fish.groupby("condition").status.apply(lambda s: int(s.eq("passed and analyzed").sum()))
    blocks.append(f"The observational pool contained {observed.Delay} paired acquisitions and {observed.Control} unpaired controls. The full inventory also includes acquisitions outside that pool. An assessable fish below a threshold can still have an uncertain response. An unassessable fish contributes to the inventory denominator and stays open.")
    positives = fish.loc[fish.joint_flag, "fish"].tolist()
    controls = fish.loc[fish.repeat_flag & fish.condition.eq("Control"), "fish"].tolist()
    blocks.append(f"Paired fish with corroborating block evidence: **{', '.join(positives) or 'none'}**. Unpaired fish with repeated Test suppression: **{', '.join(controls) or 'none'}**. The first is a candidate for conditioned expression. The second shows that the Test pattern can also occur on an unpaired schedule. The assay supplies no individual counterfactual for either fish.")
    blocks.append("The empirical control error rate is especially uncertain. Removing 23 November 2022 and recalculating the entire procedure leaves neither arm assessable. A sample with zero flags among eight assessable controls cannot establish a negligible false-positive rate in future controls.")
    blocks.append("""**Figure 3 decision.** Use the repeated-Test score and the five-trial training blocks as the transparent operational comparison. Show the continuous effects, fish-level evidence and completeness beside the counts. Keep individual learner and nonlearner assignments open for paper use. A biological margin, final cohort adjudication, precision for small responses and independent specificity evidence remain unresolved. The 2024 series supplies continuous observations but the matched reference cannot resolve the primary rank threshold. Trace and downstream stratification require a separate scoped decision.""")
    blocks += ["## Inspect one fish", """The viewer includes the full acquisition inventory. Start with the corroborated paired fish, then the flagged unpaired fish listed above. A positive plotted change means suppression relative to the fish’s own Pre cue response. A blank point marks an unavailable observation. More positive log units mean a larger proportional shift. The compact CSV preserves the values, eligibility and uncertainty fields for every fish.""",
        "<!-- FISH_EXPLORER -->",link("Download the fish-level evidence", run / "fish.csv")]
    blocks += ["## What each conversation settled",
        md_table(["Source", "Purpose", "Disposition"],[
            ["Figure 3", "Locate the first supported training response, interruptions and persistence. Compare raw trials, blocks and individual mixed effects.", "Earlier post-pairing support can corroborate Test. Show late support and a measured interruption separately. A gap leaves persistence unresolved."],
            ["Biology first", "Define what a fish did on the five Test cues. Compare two strong events with several moderate ones.", "Vigor while swimming supplies the Test flag. Report time swimming and complete stops separately. Test 1 is optional."],
            ["Reopen the criteria", "Distinguish expression during training from retention in Test. Challenge what a negative call means.", "Training alone earns no Test flag. Precise small expression is phase- and measure-specific. Use the movement pilot as a behavioral comparator."],
            ["Author’s reconciliation", "Report both levels and estimate the unpaired flag rate before deciding whether learner terminology is supportable.", "Use the same held-out rule for either arm. A measured return and a missing middle interval receive different descriptions."]]),
        link("Living notebook with the dated decisions", run.parent.parent.parent / "ClassicalConditioning Outputs/figures/figure-03/assembly/studies/learning-performance/discussion.md") + " · " + link("Scientific decision record", repo/"docs/paper/decisions.md")]
    blocks += ["## Which observations enter",
        """One fish is the unit for classification. Each eligible trial supplies one contrast. Within each window, take the median natural log of positive tail angular speeds during detected bouts. Subtract the baseline median from the cue median. Subtract that contrast from the fish’s median late-Pre contrast to obtain a suppression score. A positive value can arise from weaker cue bouts, stronger baseline bouts or both. The viewer shows the underlying windows. A shift d corresponds to multiplying the cue-to-baseline vigor ratio by exp(−d).

Use the 4 December processing pipeline with the applicable 5 December refinements and the exact replay of the December Delay shard. Baseline spans −15 to −0.10 s relative to cue onset. The cue window starts at +0.10 s and ends 0.10 s before the matched logged shock, or before the 9 s assay endpoint on unpaired and catch trials. Exclude unrelated shock overlap in either window. Compare zero margins as a sensitivity. Vigorous-bout measurements require at least 90% tracked exposure and movement in at least 10% of **valid** exposure in both windows.

Retain late Pre CS 10–14 and ordered Test CS 65–69, each with at least three eligible trials. The all-Pre sensitivity uses CS 5–14 with at least six trials. Retain every gap at its scheduled time. Baseline movement followed by cue silence is an observed stop. Silence in both windows and tracking failure are separate cases. Fraction of valid exposure moving is observed where tracking suffices. A cue without bouts has undefined bout vigor.""",
        md_table(["Primary Test disposition", "Paired", "Unpaired"],[
            [why,int(g.condition.eq("Delay").sum()),int(g.condition.eq("Control").sum())]
            for why,g in fish.groupby("repeat_reason")])]
    floors = pd.read_csv(run / "pilot-movement-floor.csv")
    blocks += [md_table(["Minimum moving exposure", "Measurable core trials", "Blocks with ≥3/5 usable"],
                [[f"{f}%", int(g.well_tracked_measurable.sum()),int(g.well_tracked_measurable.ge(3).sum())]
                 for f,g in floors.groupby("floor_percent")]),
        """The floor comparison covers late Pre, final Train and early Test on the same core schedule. Tracking and shock screening still apply at the zero movement floor. Removing a cue because movement itself decreased can remove evidence of a behavioral response. A count of 700 Hz samples is a poor proxy for the number of independent bouts.""",
        "<!-- PRECISION -->",link("Core trial identities and opportunity",run/"pilot-trials.csv") + " · " + link("Eligibility and leave-one-trial-out variability",run/"pilot-movement-floor.csv")]
    blocks += ["## How the Test scores compete",
        """The median score is the median of the observed Test shifts. For the repeat score, rank those shifts from large to small. For each k of 2 through 5 whose kth shift meets the margin, multiply k by that shift and keep the largest product. The score is zero without a qualifying repeat. One exceptional response stays visible. Two strong responses among five can contribute; only two observable trials leave assessment open. Both methods use exactly the same observations.

For the provisional magnitude margin, calculate each fish’s unscaled median absolute deviation across at least six eligible Pre contrasts. Take the median of those deviations across comparable fish outside the focal recording day, with equal fish weight. The procedure uses Pre only and ignores group labels in the margin. It gives the analysis a measurement-scale reference. Biological importance still needs author judgment. For scoring, use an upper-tail rank of (1 + the number of reference fish at least as extreme) / (1 + the number of assessable reference fish). Match series, dose and schedule and exclude the focal recording day from both margin estimation and the unpaired reference. At a 0.10 cutoff, fewer than nine reference controls leave the decision open.""",
        link("Blinded Pre profiles",run/"test-blinded-pre.csv") + " · " + link("Versioned margin recipe",run/"test-margin-rule.json")]
    selected = sensitivity.loc[sensitivity.holdout.eq("day") & ~sensitivity.match_test_count]
    blocks.append(md_table(["Event trim", "Pre cues", "Margin", "Arm","Repeat / assessable","Median / assessable"],
        [[f"{ms} ms",f"{int(pre)}–14", "Pre variability" if threshold=="pre_mad" else "20% drop",arm,
          counted(g,"repeat_flag"),counted(g,"median_flag")] for (ms,pre,threshold,arm),g in
         selected.groupby(["margin_ms","first_pre","threshold","condition"])]))
    blocks.append("The fish table gives the range of median effects after deleting one Pre or Test observation. This shows dependence on individual cues. The small number of serially ordered trials limits individual interval estimation and equivalence claims. " + link("All sensitivities, including matching the number of usable Test cues",run/"test-sensitivity.csv"))
    blocks += ["## What changes when the training method changes",
        """Start the training search only after a logged pairing, with the corresponding scheduled positions in controls. The first pre-shock response on the first paired trial provides no evidence of learning from that pairing. The block method takes the strongest supported shift across nonoverlapping scheduled blocks of five. Each block needs three usable observations. Compare the selected maximum with the *entire search* performed for each held-out control. Local indications use that same whole-search reference. The first such block bounds the first observed evidence.

The epoch model and cubic training spline estimate a fish’s full Pre-to-training change by combining a matched control mean with a fish-specific deviation. Each mixed model fits the control mean by generalized least squares and uses prespecified random-effect variance ratios and lag-dependent residual correlation. The control-anchored estimate can shrink strongly with sparse information. The comparison reference is a distribution of fish scores; the standard error of the fitted control mean cannot supply it. The epoch search uses five ten-trial epochs. The separate late-only comparator asks whether suppression is present at the end of training. No Test trial enters the training fits.""",
        md_table(["Training corroboration for the same repeated Test flag","Paired flagged / joint assessable","Unpaired flagged / joint assessable"],
            [[rule,*[f"{a.flagged}/{a.assessable}" for a in g.sort_values("condition",ascending=False).itertuples()]]
             for rule,g in fractions.loc[fractions.series.eq("All") & fractions.rule.str.startswith("Repeated Test +")].groupby("rule")]),
        "<!-- LATE -->",
        """A search-positive early interval and later attenuation can be reported separately. An observed late return within the provisional margin additionally requires all five late Pre and late Train observations, with the full observed range of their pairwise differences inside the margin. This stringent descriptive annotation is separate from the flag. Sparse late measurements leave persistence unresolved. A significant maximum somewhere in training and a late block below that threshold do not establish recovery.""",
        link("Full training estimates and whole-search ranks",training/"training-estimates.csv") + " · " +
        link("Fish effect, matched control reference and difference in log units",training/"training-control-contrasts.csv")]
    blocks += ["## How stable are the decisions?",
        """To exercise the full decision, generate synthetic datasets on the observed fish schedules and masks. Every replicate re-estimates the shared Pre reference, fold-specific magnitude margins, full training search and matched control ranks. The realistic null adds serial correlation, fish trends and a common recording-day drift. A stronger stress test makes low-valued observations more likely to disappear. The signal scenario injects a two-residual-SD decrease into paired fish on CS 20–29 and 55–64 and Tests 2 and 4. Each scenario has 1,000 independent simulated datasets. Units and signal sizes are simulation choices. Monte Carlo error describes simulation precision.""",
        md_table(["Synthetic scenario","Arm","Decision","Mean assessable","Flags / assessable","MC SE"],
            [[r.scenario,r.arm,r.endpoint,f"{r.mean_assessable:.1f}",f"{100*r.rate:.1f}%",f"{100*r.mcse:.2f} pp"]
             for r in sim.itertuples() if (r.arm=="Control" and not r.scenario.startswith("interrupted")) or
                  (r.arm=="Delay" and r.scenario.startswith("interrupted"))]),
        "<!-- TIMING -->",
        """The reference sets overlap across fish. For the empirical uncertainty check remove an entire recording day and repeat both scoring procedures for all remaining fish. This changes the reference, evaluable denominator and scores simultaneously. A deletion range describes dependence on particular days. It does not supply a population confidence interval. A small number of flags with extensive abstention cannot establish a low future control error rate.""",
        md_table(["Deleted 2022 day","Paired Test","Paired joint","Unpaired Test","Unpaired joint"],
            [[str(day),*[f"{int(g.loc[(g.condition==arm)&(g.rule==rule),'flagged'].iloc[0])}/{int(g.loc[(g.condition==arm)&(g.rule==rule),'assessable'].iloc[0])}" for arm in ("Delay","Control") for rule in ("Repeated Test","Repeated Test + training blocks")]]
             for day,g in days.loc[days.series.astype(str).eq("2022") & days.excluded_day.astype(str).str.startswith("2022")].groupby("excluded_day")]),
        "A 0/0 entry means assessment was unavailable after that deletion. The figures in this table describe retrospective replays. " + link("Full replay table",run/"day-deletion-fractions.csv")]
    names = {"movement_repeat":"Repeated movement decrease","vigor_repeat":"Repeated vigor decrease",
             "typical_ratio":"Typical trial, arithmetic ratio","typical_log_median":"Typical trial, log median",
             "joint_median":"Late Train + Test, median speed","joint_p90":"Late Train + Test, 90th percentile"}
    blocks += ["## Why the original pilots disagreed",
        """Read the original denominator beside the common-fish comparison. The restriction below keeps only fish assessable under every rule with at least three identical measured trials in each core block. The saved classification and original control reference travel with each fish. The new Test-score comparison above refits both methods on common observations.""",
        md_table(["Original method","Paired original","Unpaired original","Paired common","Unpaired common"],
         [[label,*[f"{int(g.positive.iloc[0])}/{int(g.assessable.iloc[0])}" for pop in
           ("original inventory","common three blocks and all original rules assessable") for arm in ("Delay","Control")
           for g in [original.loc[original.source_experiment.isna() & original.population.eq(pop) &
                                  original.method.eq(method) & original.condition.eq(arm)]]]] for method,label in names.items()]),
        """The movement-only candidate requires three suppressive cues above an absolute and own-Pre percentage-point margin and a day-held-out control rank. The original repeated-vigor rule used an absolute 20% drop, all Pre and reference folds. The typical-trial study compared the arithmetic ratio and median log contrast on matched trials. The median/P90 joint pilots used the final five training trials, a model-based control reference and two phase-specific thresholds. P90 was chosen after examining fast movements in a discovery fish. Its agreement with the median reflects shared underlying bouts. The arithmetic comparison is retained as historical evidence.""",
        link("Every original pilot decision",run/"pilot-fish.csv") + " · " + link("Pairwise agreement and disagreement",run/"pilot-disagreements.csv")]
    blocks += ["## Methods retained for other questions",
        md_table(["Idea and source","Status and priority"],[
            ["Corrected December continuous Pre-to-late-Train draft","Executed acquisition benchmark. Keep its continuous score and atlas linked to their event-window edition."],
            ["One-fish trial model and spline walkthrough","The trial model has a run record. The original spline walkthrough has saved source and fitted values; a separate run receipt remains unverified."],
            ["October corrected epoch BLUP","Completed historical comparison on earlier inputs. Its simulated interval coverage belongs to that model and population."],
            ["February acquisition/recovery plots and directional votes","Four adapter variants have saved historical comparison runs. The fifth LogMedian source survives; authentication of original pooled input and original results remains open."],
            ["90th-percentile speed and whole-window movement","Retain matched P90 as a sensitivity and movement as its own outcome. Either outcome triggering a learner flag would require a new combined control calibration."],
            ["Test 1, later recovery and extinction","Describe order now. A single-trial extinction or recovery-rate claim requires its own estimand and validation."],
            ["Bout onset, termination, duration, pauses and signed movement","Keep as secondary biological questions. Each needs its own opportunity denominator."],
            ["Change points, state-space models, clustering, PCA and mixtures","Revisit only for a specific unmet timing or representation question. Class separation and biological learner categories need distinct evidence."]]),
        link("Figure 3 learning notes",repo/"docs/paper/figures/figure-03/learning-notes.md") + " · " + link("February source audit",repo/"records/scientific-evidence/audits/2026-12-05-legacy-grouping-learners.md"),
        "## Evidence and reproduction", """Each table can be traced through the manifest to the producing code, output digests and December input receipts. The independent replay reconstructs both primary decisions directly from the authenticated trial shard. The active Figure 3 presentation and historical selections retain their own version records.""",
        link("Reconciled run manifest",run/"manifest.json") + " · " + link("Independent fish-by-fish replay",run/"joint-independent-replay.csv") + " · " + link("Matched-control simulation results",run/"joint-simulation.csv") + " · " + link("Corrected input execution record",earlier/"delay-cs-us-event-window-shard-20261207-v1-replay.json")]
    blocks.append(md_table(["Saved comparison","Producer or execution evidence"],[
        ["Early-Test vigor",link("Fold-based repeat pilot", earlier/"delay-test-vigor-classification-20261207-v1/run.json")],
        ["Early-Test movement",link("Day-held-out movement candidate",earlier/"figure3-delay-early-test-candidate-v2/manifest.json")],
        ["Typical trial",link("Matched ratio and log-median comparison",earlier/"delay-typical-trial-comparison-20261207-v1/run.json")],
        ["Typical and fast within-bout speeds",link("Paired median/P90 decision comparison",earlier/"delay-median-joint-20261207-v1/run.json")],
        ["Discovery-fish trial model",link("Single-fish model run",run.parent.parent.parent/"ClassicalConditioning Outputs/figures/figure-03/assembly/studies/learning-performance/early-test-trial-model-run.json")],
        ["Historical BLUP and earlier rules",link("October completed BLUP comparison",repo/"docs/running-analysis/figure3-blup-comparison.md")]]))
    return "\n\n".join(blocks) + "\n"


STYLE = """body{font:17px/1.53 'Segoe UI',sans-serif;color:#172d32;background:#f8faf8;margin:auto;padding:20px;max-width:1080px}
main{background:white;padding:clamp(12px,4vw,48px);border:1px solid #d5dfdd}h1,h2{line-height:1.16;color:#183d46}h2{margin-top:2.2em}
a{color:#116577;overflow-wrap:anywhere}table{border-collapse:collapse;font-size:.92em;min-width:min(100%,520px)}
th,td{text-align:left;padding:.38em .6em;border-bottom:1px solid #cbd9d6;vertical-align:top}th{background:#e8f1ef}
.scroll{overflow-x:auto;margin:1em 0}nav{background:#eaf1ed;padding:12px}nav a{display:inline-block;margin:.17em .7em .17em 0}
@media(max-width:600px){body{padding:4px}main{border:0}table{font-size:.84em}}
@media print{body,main{background:white;border:0;padding:0;max-width:none;font-size:10pt}nav,button,select{display:none}
.scroll{overflow:visible}thead{display:table-header-group}tr{break-inside:avoid}h2{break-after:avoid}}"""


def render(source, dest, run):
    content = source.read_text(encoding="utf-8")
    body = subprocess.run(["pandoc", "-f", "gfm+raw_html", "-t", "html5", "--wrap=none"],
                          input=content, capture_output=True, check=True, encoding="utf-8").stdout
    import re
    headings = re.findall(r'<h2 id="([^"]+)">([^<]+)</h2>', body)
    if len(headings) < 8:
        raise ValueError("Chapter navigation unavailable")
    nav = '<nav aria-label="Chapters">' + " ".join(
        f'<a href="#{key}">{label}</a>' for key,label in headings) + "</nav>"
    body = body.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    if "<!-- FISH_EXPLORER -->" not in body:
        raise ValueError("Missing explorer slot")
    body = body.replace("<!-- FISH_EXPLORER -->", profile_html(
        run, control_contrasts="training-control-contrasts.csv" in content))
    dest.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width,initial-scale=1"><title>Delay fish · Figure 3 method comparison</title>'
        f"<style>{STYLE}</style><main>{nav}{body}</main></html>", encoding="utf-8")


def publish(run, destination, insertions):
    repo = Path(__file__).resolve().parents[3]
    manifest = json.loads((run / "manifest.json").read_text())
    authenticate(run / "manifest.json")
    for path, want in manifest["components"].items():
        if authenticate(run / path) != want:
            raise ValueError(f"Different component {path}")
    training = run / manifest["training"]
    contrast_manifest = training / "training-control-contrasts-manifest.json"
    contrast_identity = authenticate(contrast_manifest)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp)/destination.name
        stage.mkdir()
        source = manuscript(run, training, repo)
        for key, passage in insertions.items():
            source = source.replace("<!-- " + key + " -->", passage)
        if any("<!-- " + k + " -->" in source for k in ("PRECISION","LATE","TIMING")):
            raise ValueError("Study evidence section incomplete")
        (stage/"study.md").write_text(source, encoding="utf-8")
        render(stage/"study.md",stage/"study.html",run)
        # Snapshot exact working sources alongside the maintained editable text.
        shutil.copyfile(__file__, stage/"study-producer.py")
        shutil.copyfile(Path(__file__).with_name("delay_study_profiles.py"),stage/"profiles-source.py")
        shutil.copyfile(Path(__file__).with_name("delay_study_evidence.py"),stage/"evidence-source.py")
        meta = dict(source="study.md", study="study.html", command=sys.argv,
                    run=str(run.resolve()), run_sha256=digest(run/"manifest.json"),
                    training_contrasts_manifest=str(contrast_manifest.resolve()),
                    training_contrasts_sha256=contrast_identity,
                    files={p.name:digest(p) for p in stage.iterdir()})
        (stage/"study-manifest.json").write_text(json.dumps(meta,indent=2))
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--render-source",type=Path,help="Render manually edited Markdown to a fresh HTML file")
    args = parser.parse_args()
    if args.render_source:
        if args.destination.exists():
            raise FileExistsError(args.destination)
        render(args.render_source,args.destination,args.run)
    else:
        from scripts.paper.figure_03.delay_study_evidence import evidence_sections
        publish(args.run,args.destination,evidence_sections(args.run))

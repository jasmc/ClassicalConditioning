"""Read-only evidence checks. Only explicit dependency bindings supply authority."""
import argparse
import json

from classical_conditioning.reviews.evidence_graph import (
    Binding, check_graph, digest, evidence_path, package_nodes, require_matches,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["inspect", "verify", "changed", "explain", "review"])
    parser.add_argument("scope", choices=["figure2", "cohort", "delay", "stillness", "vigor", "trajectory"])
    parser.add_argument("--changed", action="append", help="Exact input path or member key from inspect")
    parser.add_argument("--measure", choices=["log-difference", "arithmetic-ratio"])
    args = parser.parse_args()
    if args.scope != "figure2" and (args.measure or args.changed):
        parser.error("Only figure2 takes panel measures or named dependencies")
    if args.measure and args.operation in ("inspect", "changed"):
        parser.error("Use verify, explain or review to check a measure")
    if args.changed and args.operation != "changed":
        parser.error("--changed requires changed")
    result = {"scope": args.scope, "scientific_validity": "requires scientific review",
              "author_approval": "not inferred", "release_ready": False,
              "lineage": "raw processing not independently verified here",
              "execution": "not verified", "computation": "not checked"}
    try:
        if args.scope in {"stillness", "vigor", "trajectory"}:
            from scripts.reviews.delay_cases import review
            result.update(review(args.scope))
        elif args.scope == "delay":
            from scripts.paper.figure_03.learner_pilot import DEFAULT_DATA, replay
            pilot = replay(DEFAULT_DATA)
            result.update(status="supported", computation="early-Test calls reproduced",
                          execution=pilot["evidence"], integrity="pinned pilot inputs checked",
                          scientific_status=pilot["status"], limits=pilot["limits"])
            if args.operation != "inspect":
                result.update(thresholds=pilot["thresholds"], threshold_switches=pilot["threshold_switches"])
        elif args.scope == "cohort":
            from scripts.reviews.check_figure2_cohort_claim import PACKAGE, REVIEW, ROOT, check
            report = check(REVIEW, evidence_path(ROOT.parent / PACKAGE))
            result.update(report, computation=report["status"], integrity="roster and dispositions matched")
        else:
            from scripts.reviews.figure2_evidence import assess
            assess(result, args.operation, args.changed, args.measure)
    except (OSError, ValueError, TypeError, KeyError, AssertionError, ImportError) as exc:
        result.update(status="insufficient evidence", reason=str(exc) or type(exc).__name__)
    print(json.dumps(result, indent=2, default=str))
    return int(result["status"] not in {"supported", "inspected", "matched"})


if __name__ == "__main__":
    raise SystemExit(main())

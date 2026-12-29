# Classical Conditioning

**Fish catalogue, 29 December 2026** · [Workbook](<../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v01/Historical experiment and fish inventory - paper memberships.xlsx>) · [Panel index](<../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v01/panel-fish.tsv>) · [Coverage and gaps](<../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v01/coverage.tsv>) · [Figure 2 schedule decisions](<../Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v01/membership-changes.tsv>). Use the Figure 2 candidate field for the 28 December draft. The selected field describes the earlier display.

Analysis of tail tracking from a head-fixed larval-zebrafish conditioning assay.

Start with the [paper figures](docs/paper/figures/README.md) for selected panels, scientific purpose, legends and review. The [documentation guide](docs/README.md) separates paper work, running the analysis and project maintenance.

| Need | Canonical home |
|---|---|
| Fish catalog and paper cohorts | [Identity and scope](#fish-and-experiment-catalogue) · [December 29 Excel catalog](<F:/Analysis + Paper/Processed Data/paper-behavioral-reanalysis/fish-experiment-memberships-20261229-v01/Historical experiment and fish inventory - paper memberships.xlsx>) · [Catalog evidence](records/scientific-evidence/audits/behavioral-fish-source-audit-2026-11-14.md) |
| Figures and panel work | [Paper figures](docs/paper/figures/README.md) |
| Compare discussions and approaches for Figure 2 G/H/I and Figures 3/4 | [Review library and project entry point](docs/paper/figures/review-library.md) |
| Shared scientific definitions | [Methods](docs/paper/methods/README.md) |
| Accepted choices and open paper questions | [Decisions](docs/paper/decisions.md) and [paper review](docs/paper/review.md) |
| Run, resume or troubleshoot the code | [Running the analysis](docs/running-analysis/README.md) |
| Configure a run and understand its outputs | [Parameters](docs/running-analysis/parameters.md) and [outputs](docs/running-analysis/outputs-and-provenance.md) |
| Folder rules, governance and project storage | [Project maintenance](docs/project-maintenance/README.md) |
| Exact frozen versions and supporting evidence | [Records](records/README.md) |
| Future implementation and progress | [Plans](Plans/README.md) and [implementation index](Plans/IMPLEMENTATION_STEP_INDEX.md) |

## Fish and experiment catalogue

Start with **Coverage**. Filter **Panel fish** by layout and panel, then match the full **Fish key** and assay to the trial tables. **Fish review** and **Processing** show open checks and the evidence available for each acquisition. The inventory, 28 December candidate memberships and schedule decisions are retained with their original meanings. The index covers named drafts and studies only. A matching run record alone cannot certify final release.

The [earlier catalogue producer](scripts/reviews/fish_catalogue_current_figures.py) binds its inputs in `manifest.json`. Keep them for replay. Follow the [update procedure](docs/project-maintenance/analysis-and-paper.md#maintain-the-fish-catalog) when advancing this entry.

## Set up and run

Use CPython 3.12 or 3.13 and the locked environment:

```sh
uv sync --frozen --all-extras
uv run python -m unittest discover -s tests
```

Copy [the strict JSON example](configs/example-run.json), set the raw and derived data paths, and run:

```sh
uv run classical-conditioning run-pipeline --config configs/example-run.json
```

The routine pipeline inventories recordings, verifies or creates lossless intake, runs behavioral analysis on the common 700 Hz capture-time grid and schedules every ready descriptive figure. Failures and blocked outputs are recorded in the run ledger. Follow the [run/resume guide](docs/running-analysis/run-pipeline.md) for recovery; use [parameters](docs/running-analysis/parameters.md) instead of an independent option table here.

## Scientific authority and preservation

Accepted scoped freezes govern their panels. An older whole assembly does not override a newer selection, and a presentation draft does not replace frozen science. Use the figure workflow and scoped current state to resume the recorded frozen display or active draft. Whole-figure and release approval remain separate.

Keep raw data, accepted frozen bytes and hashes intact. Supported code lives in `src/`, reusable tools in `scripts/`, and tests in `tests/`; inherited reference code remains in `legacy/`. Use the verified PC project home on F: for current outputs and numerical payloads. Use [storage guidance](docs/project-maintenance/storage.md) and exact relocation/hash resolution for historical artifacts.

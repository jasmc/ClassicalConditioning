"""Run the independent, source-only technical protocol sensitivity."""

from pathlib import Path as _CommandPath
import sys as _command_sys
_COMMAND_REPOSITORY = next(p for p in _CommandPath(__file__).resolve().parents
                           if (p / "pyproject.toml").is_file() and (p / "src/classical_conditioning").is_dir())
_command_sys.path[:0] = [str(_COMMAND_REPOSITORY), str(_COMMAND_REPOSITORY / "src")]

import argparse
import os
from pathlib import Path
import sys
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.path.insert(0,str(_COMMAND_REPOSITORY/'src'))
from threadpoolctl import threadpool_limits
from classical_conditioning.analysis.inference.panel_g_technical import run_technical_followup
from classical_conditioning.external_artifacts import relocated_external_directory, resolve_artifact

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    namespace=Path('/Volumes/JOAQUIM/ClassicalConditioning Outputs/figures/figure-02/panel-g/versions/figure2-G-independent-review')
    namespace = relocated_external_directory(namespace, for_write=True).resolve()
    output = relocated_external_directory(args.output_dir, for_write=True).resolve()
    if not output.is_relative_to(namespace):
        raise ValueError(f'Use the dedicated external G namespace at {namespace}')
    parent = resolve_artifact(args.parent / "artifact-manifest.json").parent
    with threadpool_limits(1):
        run_technical_followup(parent, output)

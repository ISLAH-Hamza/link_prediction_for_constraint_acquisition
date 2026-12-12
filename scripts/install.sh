#!/bin/bash
# One-time installation in ./env, run from the repository root: bash scripts/install.sh
# Load the cluster's Python module first if it uses modules (e.g. module load Python/3.11).
# Python 3.10 to 3.13. Another interpreter: PYTHON=/path/to/python3 bash scripts/install.sh
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
$PY -c 'import sys; v = sys.version_info; assert (3, 10) <= v[:2] <= (3, 13), f"Python {v.major}.{v.minor}: 3.10 to 3.13 needed"; print("Python", sys.version.split()[0])'
$PY -m venv env
# loaded modules, so that the Slurm jobs load them again
if [ -n "$LOADEDMODULES" ]; then echo "$LOADEDMODULES" > modules.txt; else rm -f modules.txt; fi
source env/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu || pip install torch
pip install -r requirements.txt
pip install -e ".[test]"
mkdir -p logs results
python -c "import mlquacq, pycona, cpmpy, torch, torch_geometric, sklearn, networkx, imblearn, platform; print('OK  python', platform.python_version(), '| pycona', pycona.__version__, '| cpmpy', cpmpy.__version__, '| torch', torch.__version__)"

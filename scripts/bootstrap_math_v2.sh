#!/usr/bin/env bash
# CPU-only v2 contract/fault milestone. No services or shared GPU jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
math_env="${MATH_V2_ENV:-.venv-math-v2}"
math_python="${PYTHON:-python3.11}"
math_output="${1:-work/math-v2-smoke}"
if [[ ! -x "$math_env/bin/python" ]]; then
  "$math_python" -c 'import sys; assert sys.version_info[:2] in ((3,10),(3,11)), "Use Python 3.10/3.11 for the frozen CPU lock"'
  "$math_python" -m venv "$math_env"
  "$math_env/bin/python" -m pip install -r configs/requirements-cpu.txt
fi
"$math_env/bin/python" - <<'PY'
from importlib.metadata import version
assert version('torch').split('+')[0] == '2.6.0', 'CPU smoke requires pinned torch2.6.0'
assert version('numpy') == '1.26.4', 'CPU smoke requires pinned numpy1.26.4'
PY
"$math_env/bin/python" -m unittest discover -s tests -p 'test_*v2.py' -v
"$math_env/bin/python" scripts/smoke_math_v2.py --output "$math_output"

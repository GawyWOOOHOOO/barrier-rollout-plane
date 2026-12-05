#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
.venv/bin/python -m pip install -r configs/requirements-cpu.txt
PATH="$PWD/.venv/bin:$PATH" bash scripts/smoke.sh

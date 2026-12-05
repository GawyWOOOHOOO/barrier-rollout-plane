#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m unittest discover -s tests -p 'test_store.py' -v
python3 -m unittest discover -s tests -p 'test_scheduling.py' -v
if python3 -c 'import torch' 2>/dev/null; then
  python3 -m unittest discover -s tests -p 'test_model.py' -v
  python3 -m rollout_plane.train --output "work/smoke-$(date +%s)" --updates 2 --seed 17
fi

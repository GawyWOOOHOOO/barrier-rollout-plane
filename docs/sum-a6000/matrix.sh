#!/usr/bin/env bash
# Run inside gpu_guard from the clean frozen project root. OUTPUT must be fresh.
set -euo pipefail
output=${1:?provide fresh evidence directory}
python_bin=${PYTHON:?provide absolute pinned-env Python}
manifest=${MANIFEST:?provide frozen manifest path}
[[ -r "$manifest" ]]
mkdir "$output"

run_case() {
    local seed=$1 arm=$2 scenario=$3 name=$4
    "$python_bin" -m rollout_plane.window_v2 --manifest "$manifest" \
        --output "$output/$name" --backend hf --learner-device cuda:0 \
        --rollout-devices cuda:1,cuda:1 --seed "$seed" --arm "$arm" --scenario "$scenario" \
        >"$output/$name.stdout.json"
}

audit_pair() {
    "$python_bin" -m rollout_plane.audit_v2 "$output/$1" --manifest "$manifest" \
        --compare "$output/$2" >"$output/$1-vs-$2.audit.json"
}

for seed in 17 29 43; do
    if [[ $seed == 29 ]]; then
        arms=(overlap sync)
    else
        arms=(sync overlap)
    fi
    for arm in "${arms[@]}"; do
        run_case "$seed" "$arm" clean "$seed-$arm"
    done
    audit_pair "$seed-sync" "$seed-overlap"
done
run_case 17 overlap worker-death 17-worker-death
audit_pair 17-overlap 17-worker-death
"$python_bin" - "$output" "$manifest" <<'PY'
import json
from pathlib import Path
import sys

from rollout_plane.audit_v2 import audit, validate_case

output = Path(sys.argv[1])
manifest = json.loads(Path(sys.argv[2]).read_text())
for name in ("17-sync", "17-overlap", "29-overlap", "29-sync", "43-sync", "43-overlap", "17-worker-death"):
    label = name.split("-", 1)[1]
    run = output / name
    summary = audit(run, manifest)
    execution = {"arm": summary["arm"], "scenario": summary["scenario"], "invocation_exitcodes": [0]}
    validate_case(label, run, execution, summary)
    assert summary["backend"] == "hf"
    assert summary["device_allocation"] == {"learner_device": "cuda:0", "rollout_devices": ["cuda:1", "cuda:1"]}
    (output / f"{name}.audit.json").write_text(json.dumps(summary, indent=2) + "\n")
PY

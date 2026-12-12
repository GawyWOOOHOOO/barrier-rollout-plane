#!/usr/bin/env bash
# Run under gpu_guard from the isolated frozen project root.
set -euo pipefail
: "${PYTHON:?provide pinned environment interpreter}"
root=${1:?provide fresh evidence directory}
manifest=configs/sum-natural-a6000.json
mkdir "$root"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
sha256sum -c docs/natural-a6000/manifest.sha256 >"$root/manifest-check.txt"
"$PYTHON" scripts/natural_dev_probe.py --manifest "$manifest" \
    --learner-device cuda:0 --rollout-device cuda:1 >"$root/dev.json" 2>"$root/dev.stderr"
matrix="$root/matrix"
mkdir "$matrix"
while read -r seed first second; do
    for arm in "$first" "$second"; do
        case_name="$seed-$arm"
        "$PYTHON" -m rollout_plane.window_v2 --manifest "$manifest" \
            --output "$matrix/$case_name" --backend hf --seed "$seed" \
            --arm "$arm" --scenario clean --learner-device cuda:0 \
            --rollout-devices cuda:1,cuda:1 >"$matrix/$case_name.stdout.json" 2>"$matrix/$case_name.stderr"
        "$PYTHON" -m rollout_plane.audit_v2 "$matrix/$case_name" --manifest "$manifest" \
            >"$matrix/$case_name.audit.json"
    done
    "$PYTHON" -m rollout_plane.audit_v2 "$matrix/$seed-sync" --manifest "$manifest" \
        --compare "$matrix/$seed-overlap" >"$matrix/$seed-sync-vs-$seed-overlap.audit.json"
done < <("$PYTHON" - "$manifest" <<'PY'
import json
import sys
with open(sys.argv[1]) as file:
    m = json.load(file)
assert m["stragglers"] == [] and m["scenarios"] == {"clean": {}}
assert m["token_caps"] == [40] * m["samples_per_update"]
for seed in m["seeds"]:
    print(seed, *m["measurement"]["arm_order_by_seed"][str(seed)])
PY
)
test "$(find "$matrix" -maxdepth 1 -name '*-vs-*.audit.json' | wc -l)" -eq 3
printf '%s\n' complete >"$root/matrix-completed"

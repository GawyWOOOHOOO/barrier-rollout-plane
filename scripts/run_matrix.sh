#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ROLLOUT_GPUS:?Set authorized idle physical GPUs, e.g. 0,1}"
result_root="${1:?Fresh local-disk result directory required}"
if [[ -e "$result_root" && "${2:-}" != --resume-completed ]]; then
  echo 'Result directory exists; use --resume-completed to validate/skip finished runs.' >&2
  exit 1
fi
mkdir -p "$result_root"
python_bin="${PYTHON:-python3}"
rollout_device=cuda:0
if [[ "$ROLLOUT_GPUS" == *,* ]]; then rollout_device=cuda:1; fi
for seed in 17 29 43; do
  arms='sync overlap'
  if [[ "$seed" == 29 ]]; then arms='overlap sync'; fi
  for arm in $arms; do
    if [[ -f "$result_root/train-${seed}-${arm}/result.json" ]]; then
      "$python_bin" -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); m=json.loads((p/"manifest.json").read_text())["manifest"]; r=json.loads((p/"result.json").read_text()); assert m=={"config":json.loads(Path("configs/experiment-hf.json").read_text()),"seed":int(sys.argv[2]),"arm":sys.argv[3],"learner_device":"cuda:0","rollout_device":sys.argv[4]}; assert not r["resumed"] and len(r["history"])==m["config"]["updates"]' "$result_root/train-${seed}-${arm}" "$seed" "$arm" "$rollout_device"
      continue
    fi
    "$python_bin" -m rollout_plane.gpu_guard --gpus "$ROLLOUT_GPUS" \
      --telemetry "$result_root/train-${seed}-${arm}-gpu.jsonl" -- \
      "$python_bin" -m rollout_plane.train --config configs/experiment-hf.json \
      --output "$result_root/train-${seed}-${arm}" --seed "$seed" --arm "$arm" \
      --learner-device cuda:0 --rollout-device "$rollout_device"
  done
done
for repeat in 0 1 2; do
  policies='fifo length_aging'
  if [[ "$repeat" == 1 ]]; then policies='length_aging fifo'; fi
  for policy in $policies; do
    if [[ -f "$result_root/serve-${repeat}-${policy}/result.json" ]]; then
      "$python_bin" -c 'import hashlib,json,sys; from pathlib import Path; r=json.loads(Path(sys.argv[1]).read_text()); assert r["manifest_sha256"]==hashlib.sha256(Path("configs/serving.json").read_bytes()).hexdigest() and r["policy"]==sys.argv[2] and r["backend"]=="hf"' "$result_root/serve-${repeat}-${policy}/result.json" "$policy"
      continue
    fi
    "$python_bin" -m rollout_plane.gpu_guard --gpus "${ROLLOUT_GPUS%%,*}" \
      --telemetry "$result_root/serve-${repeat}-${policy}-gpu.jsonl" -- \
      "$python_bin" -m rollout_plane.serve_bench --config configs/serving.json \
      --output "$result_root/serve-${repeat}-${policy}" --backend hf --device cuda:0 --policy "$policy"
  done
done

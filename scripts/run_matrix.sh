#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ROLLOUT_GPUS:?Set authorized idle physical GPUs, e.g. 0,1}"
result_root="${1:?Fresh local-disk result directory required}"
test ! -e "$result_root"
mkdir -p "$result_root"
python_bin="${PYTHON:-python3}"
rollout_device=cuda:0
if [[ "$ROLLOUT_GPUS" == *,* ]]; then rollout_device=cuda:1; fi
for seed in 17 29 43; do
  arms='sync overlap'
  if [[ "$seed" == 29 ]]; then arms='overlap sync'; fi
  for arm in $arms; do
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
    "$python_bin" -m rollout_plane.gpu_guard --gpus "${ROLLOUT_GPUS%%,*}" \
      --telemetry "$result_root/serve-${repeat}-${policy}-gpu.jsonl" -- \
      "$python_bin" -m rollout_plane.serve_bench --config configs/serving.json \
      --output "$result_root/serve-${repeat}-${policy}" --backend hf --device cuda:0 --policy "$policy"
  done
done

# Variable-length A6000 rollout experiment

Across three matched seeds, within-batch overlap raised accepted training
throughput by a median **8.1%** and full-run throughput by **6.5%**. The paired
arms used identical trajectories, behavior probabilities, update and final
weights, optimizer state, and held-out evaluation outputs. The eight-question
arithmetic evaluation stayed at **6/8** before and after each run.

- [Findings and timing definitions](findings.md)
- [Frozen protocol](protocol.md) and [task manifest](../../configs/sum-natural-a6000.json)
- [Per-run results and paired audits](matrix/) and [aggregated metrics](metrics.json)
- [Train-only GPU admission result](dev.json)

The public evidence contains the measured results and audit outputs. Full
checkpoints, rollout journals and device diagnostics are omitted. The report
command exercises the archived comparison. The GPU rerun generates fresh
checkpoints and journals and runs the full paired audit.

## Regenerate the report

From the repository root, use Python 3 and a fresh output directory.

```sh
python3 docs/natural-a6000/report.py \
  --manifest configs/sum-natural-a6000.json \
  --matrix docs/natural-a6000/matrix --output work/natural-report
cmp docs/natural-a6000/metrics.json work/natural-report/metrics.json
```

## Rerun on two GPUs

The measured source snapshot was `ed7080e7b79ff87b42218649c25c0a87c1abe4b4`.
This repository includes its runtime, manifests and launch scripts. The
measured environment used Linux, two RTX A6000s, driver 560.35.03 and Torch
2.6.0+cu124. Use two idle GPUs in an authorized allocation. The GPU guard
checks idle admission and coordinates this project's jobs. Use local storage.

Run from the repository root. The model download stages the exact revision
before the runner switches Hugging Face to offline mode.

```sh
python3 -m venv .venv
export PYTHON="$PWD/.venv/bin/python"
"$PYTHON" -m pip install -r configs/requirements-gpu.txt
"$PYTHON" -m pip check
"$PYTHON" - <<'PY'
from huggingface_hub import snapshot_download
from rollout_plane.hf_model import MODEL_NAME, MODEL_REVISION

snapshot_download(MODEL_NAME, revision=MODEL_REVISION)
PY
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p work
# Replace 0,1 with the two allocated physical devices.
timeout --foreground --signal=TERM 2700 \
  "$PYTHON" -m rollout_plane.gpu_guard --gpus 0,1 \
  --telemetry work/natural-gpu.jsonl -- \
  bash scripts/run_natural_a6000.sh work/natural
python3 docs/natural-a6000/report.py \
  --manifest configs/sum-natural-a6000.json \
  --matrix work/natural/matrix --output work/natural-rerun-report
```

The launcher checks the frozen manifest, runs a train-only GPU admission
probe, alternates arm order by seed, then audits each pair. Timing will vary by
environment. The comparison counts accepted training tokens, including EOS.
The train clock includes worker startup and checkpoint commits. The full
clock also includes learner setup and evaluation.

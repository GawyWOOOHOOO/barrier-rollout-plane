# A6000 arithmetic rollout with injected stragglers

The measured source snapshot was `315e2681914f05ac701136f243697b268032ede1`.
See the [findings](findings.md), [run results and audits](matrix/), [aggregate
metrics](metrics.json), [train-only probe](dev.json), and [frozen two-term sum
manifest](../../configs/sum-a6000.json). Two RTX A6000s ran three matched seed
pairs. Each pair accepted eight trajectories per arm over two Adam updates.
Terminal reward used exact first-line integer matching. Held-out score was 4/6
before and after every run.

## Worker recovery

The separate fault run killed a worker after durable staging and before its
acknowledgment. One replacement started and the original attempt-1 sample was
accepted once. The paired audit matched semantic trajectories, parameters,
optimizer state and held-out outputs to the clean overlap arm. Policy lag and
duplicate acceptance were zero. The clean timing comparison excludes this run.
[Fault record](matrix/17-worker-death/worker-fault.json) ·
[Paired recovery audit](matrix/17-overlap-vs-17-worker-death.audit.json)

The published JSON preserves measured outcomes and audit records. Full
checkpoints and SQLite journals are regenerated when the matrix runs.

## Rerun on two GPUs

Prepare the pinned GPU environment and offline model cache as in the
[variable-length setup](../natural-a6000/README.md#rerun-on-two-gpus).
Use two idle GPUs in an authorized allocation and run from the repository root.
The two studies share the same learner and worker runtime.

```sh
export PYTHON="$PWD/.venv/bin/python"
export PYTHONPATH="$PWD" MANIFEST=configs/sum-a6000.json
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
sha256sum -c docs/sum-a6000/manifest.sha256
mkdir -p work
# Replace 0,1 with the two allocated physical devices.
timeout --foreground --signal=TERM 2700 \
  "$PYTHON" -m rollout_plane.gpu_guard --gpus 0,1 \
  --telemetry work/sum-gpu.jsonl -- bash -c '
    "$PYTHON" docs/sum-a6000/dev_probe.py --manifest "$MANIFEST" \
      --learner-device cuda:0 --rollout-device cuda:1 > work/sum-dev.json &&
    bash docs/sum-a6000/matrix.sh work/sum-matrix
  '
```

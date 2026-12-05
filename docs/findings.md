# Results and engineering assessment

Measured December 5, 2026. The strict-policy overlap experiment succeeded within
its narrow reference-backend scope. It did not establish optimized inference
throughput or an overall serving-tail improvement.

## Matched training comparison

Three seeds (17, 29, 43), eight updates per run, 16 trajectories and 56 response
tokens per update, using the same two RTX 2080 Ti 11 GB devices in every arm.
Seed 29 reverses arm order. There are 768 accepted trajectories and 2,688 accepted
training tokens across all six runs. Each run executes real q/v LoRA updates of
pinned SmolLM2-135M-Instruct: 230,400 trainable parameters out of 134,745,408.

| Metric | Synchronous | Overlap |
| --- | ---: | ---: |
| Accepted training tokens per arm | 1,344 | 1,344 |
| Total training wall, three seeds | 590.140 s | 492.243 s |
| Accepted tokens / training second | 2.277 | 2.730 |
| Accepted tokens / full run second, including initialization/evaluation | 1.809 | 2.073 |
| Host sample wait / compute window | 48.22% | 35.26% |
| Mean initial frozen-grid sampled reward | 0.3633 | 0.3633 |
| Mean final frozen-grid sampled reward | 0.5521 | 0.5521 |
| Mean final greedy reward | 0.5625 | 0.5625 |

Pooled training throughput rose **19.9%**; the paired seed gains were **21.1%,
19.8% and 18.8%**. Including initialization and evaluation, accepted-token rate
rose **14.6%**. Training wall includes worker startup, model/checkpoint loading,
hashing and checkpoint writes within the update loop. Full run wall also includes
the initial learner load/checkpoint and initial/final evaluation.

All three pairs have byte-identical final model hashes, identical frozen-grid
evaluation and identical token IDs/behavior log probabilities for every training
request. Every update's measured probability mismatch is **0** under a frozen
1e-5 rejection tolerance. Version lag and drop count are both zero. Gradients
accumulate in identical sample order; an optimizer step occurs only after the
complete current-version batch. The reward is fraction of correct digits on copy
and modular-count tasks, not a reasoning benchmark. Evaluation uses fixed seeds
and a stable 32-prompt grid; prompt combinations can appear during training.

The GPU guard observed about **0.779 device-hours for training runs** and
**0.025 device-hours for serving**, counting each selected GPU over its whole
observed job interval, including idle allocation, loading and evaluation.
Diagnostics/preflights are separate. Peak sampled NVML memory was 769 MiB on
the learner and 775 MiB on the rollout device. The experiment is small and far
from GPU saturation.

Whole-run sampled learner-device utilization averaged about 6.98% synchronously
and 8.00% with overlap. Its zero-utilization observation fraction fell from 33.3%
to 22.8%; the rollout device's fraction fell from 74.4% to 71.0%. These are coarse
NVML observations, including evaluation, with a nominal 500 ms sleep plus query
overhead. They are not continuous kernel-idle measurements or independent
samples. Actual scrape offsets and per-run summaries remain in the evidence.

## Serving: a useful tradeoff, not a capacity gain

One nonpreemptive worker replays 24 requests, 96 requested output tokens per
arm, in three matched repetitions. Same model, prompts, per-request seeds,
arrivals and token budgets; the middle repetition reverses policy order. All
144 requests succeed, and tokens/log probabilities match across dispatch arms.
The class/budget predictor is declared before comparisons and never reads
realized completion lengths. Responses have forced exact budgets, so this does
not test a learned predictor or natural EOS distributions.

| Metric, three repeats | FIFO | Length-aware aging |
| --- | ---: | ---: |
| Short-request mean TTFT | 2.746 s | 0.822 s |
| Mean per-run short-request p95 TTFT | 4.367 s | 3.486 s |
| Long-request mean TTFT | 2.426 s | 3.391 s |
| Mean per-run long-request p95 TTFT | 4.507 s | 4.512 s |
| Overall throughput range | 13.995–14.055 tokens/s | 13.950–14.088 tokens/s |
| Overall p95 TTFT range | 4.607–4.633 s | 4.593–4.653 s |

Prioritizing short budgets reduces short-job head-of-line blocking, while moving
waiting time to long jobs. FIFO has lower overall p95 in two of three repeats;
the aggregate throughput/tail differences are small and mixed. There is **no
demonstrated overall tail-latency or capacity improvement**. Aging only acts at
dispatch opportunities and cannot preempt a long running response. Offered
arrivals span 1.5 seconds; elapsed throughput includes draining the finite queue.
Model loading and one fixed long-budget warmup are outside serving timing.

## Real fault and numerical checks

The [GPU fault audit](measured-v1/fault-hf.json) records an actual SIGKILL of the
owned pretrained rollout process after durable staging and before coordinator
confirmation. The staged sample retained attempt 1 and its original payload
hash. Resumption yielded **16 acceptance events for 16 unique IDs**, and the same
final weight hash and evaluation as an uninterrupted control. The
[pinned CPU audit](measured-v1/fault-cpu.json) independently verifies the same
replay contract on the tiny backend.

The CPU suite ran 41 tests: 40 passed and the CUDA-only case was skipped on the
CPU host. Nine targeted model tests then passed on the GPU host, including that
CUDA case. Tests cover queue capacity, immutable IDs, late/conflicting/duplicate
completion, stale run/policy rejection, fenced retry after actual process death
before staging, durable recovery after death, learner replay, probability
matching, report corruption rejection and owned-process-group termination.

Acceptance commits data-plane availability, not optimizer state. An unfinished
learner batch is replayed from the last atomic model/optimizer checkpoint; see
[recovery boundaries](engineering-notes.md). One coordinator and retained local
disk are assumed. Host/disk loss and multi-coordinator failover are untested.

## Bottleneck decision

The [warmed eight-token score/backward profile](measured-v1/profile-hf.json)
records **6,216 aten::mm calls** and **44,295 cudaLaunchKernel API calls**, with
484 MiB peak allocated tensor memory. Its aten::mm self CPU time is about 736 ms
versus 59.5 ms self device time; profiling overhead is included and these are not
an overhead-free wall-time decomposition.

The code performs a complete eager prefix forward for every scored token, so
eight response tokens traverse the model eight times. That operator/launch
volume, low sampled GPU utilization and small memory footprint support treating
host dispatch/recomputation as the next bottleneck, rather than adding larger
queues or more rollout GPUs. Per-update worker creation and full checkpoint
loading also remain in measured time. The engineering decision for this version
was to retain the auditable same-shape probability path and measure its limits.
Persistent workers, KV caching or one-pass scoring need a fresh numerical-parity
gate and new measurements. There is no claim that this path matches optimized
vLLM/SGLang throughput, and neither engine was integrated into this trainer.

## Reproduce and inspect

```bash
bash scripts/bootstrap.sh
# On an authorized Linux GPU allocation, new isolated environment:
python3 -m venv .venv
.venv/bin/python -m pip install -r configs/requirements-gpu.txt
ROLLOUT_GPUS=0,1 PYTHON=.venv/bin/python bash scripts/run_matrix.sh work/reproduction
python3 scripts/report.py --results work/reproduction --output work/reproduction-report
# Separate diagnostics, after the comparison releases its GPUs:
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/fault_demo.py \
  --config configs/experiment-hf.json --device cuda:0 --output work/fault-reproduction
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/profile_step.py \
  --backend hf --device cuda:0 --output work/profile-reproduction.json
```

Inspect allocation before diagnostics or run them through rollout_plane.gpu_guard
as in the matrix launcher. No service port is opened by this backend. The matrix
supports --resume-completed to validate and skip finished runs; it does not blend
incomplete/recovered timing into comparisons. Standalone learner recovery uses
--resume and is excluded from performance aggregation.

[Generated report](measured-v1/report.md), [compact raw metrics/traces](measured-v1/results.json),
[compressed training tokens/probabilities](measured-v1/training-samples.json.gz),
[raw GPU observations](measured-v1/gpu-telemetry.json.gz),
[source/environment lock](measured-v1/source-environment.json),
[training manifest](../configs/experiment-hf.json) and
[serving manifest](../configs/serving.json) retain the evidence and limits.
Source file hashes match the frozen model/trainer code; orchestration fixes
during the matrix only affected preflight idle settling and process cleanup.
Three seeds/repeats are descriptive evidence, not a significance claim. Shared
CPU/storage/thermal effects are not isolated by an idle-GPU check.

## Verified resume candidate

Implemented a SQLite-backed rollout plane with fenced leases, idempotent
acceptance and atomic learner replay; benchmarked same-version gradient overlap
with real SmolLM2 LoRA updates on two RTX 2080 Ti GPUs, measuring 19.9% higher
accepted training-token throughput across three paired seeds with identical
weights/evaluation, plus actual worker-SIGKILL recovery.

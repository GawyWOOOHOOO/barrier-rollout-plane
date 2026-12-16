# Barrier Rollout Plane

A durable rollout pipeline overlaps LoRA gradient computation with the remaining
rollouts from the same frozen policy. The learner takes one optimizer step after
the full batch arrives. SQLite records staged samples and fences retries so
a restarted worker can recover a completion without accepting it twice.

## Measured results

| Workload | Hardware | Accepted training tokens/s | Full-run tokens/s |
| --- | --- | ---: | ---: |
| [Variable-length arithmetic, no injected delays](docs/natural-a6000/README.md) | 2 RTX A6000s | **+8.1%** median paired | **+6.5%** median paired |
| [Arithmetic with injected stragglers](docs/sum-a6000/README.md) | 2 RTX A6000s | +15.8% median paired | +10.9% median paired |
| [Constrained digit rollouts](docs/findings.md) | 2 RTX 2080 Ti GPUs | +19.9% pooled | +14.6% pooled |

In the variable-length experiment, overlap improved training throughput in all
three matched seeds (+6.2% to +8.4%). Each arm accepted 2,195 tokens across the
three seeds. Completions ranged from 15 to 40 tokens, with 16 of 60 ending at
sampled EOS and 44 reaching the common cap. Each pair matched trajectory and
behavior-probability evidence, per-update weights, final optimizer state and
evaluation outputs. Held-out exact accuracy stayed at 6/8 before and after
training. These are descriptive measurements on SmolLM2-135M-Instruct for a
small synthetic task. The studies vary in prompts and update structure as well
as delay settings.

In a separate A6000 recovery run, a pretrained worker received SIGKILL after
durable staging and before acknowledgment. One replacement worker started. The
learner accepted the original attempt once, and the recovered run matched the
clean run's trajectories, final parameters, optimizer state and evaluation.
[Fault and paired audit evidence](docs/sum-a6000/README.md#worker-recovery)

## CUDA Graph decode

A separate [width-eight Qwen3-0.6B study](docs/decode-graph/README.md) measured
**4.52× median steady training throughput** for CUDA Graph replay versus eager
execution of the same static KV-cache forward. The paired graph/static runs
matched all 72 training trajectories and likelihood vectors, nine adapter and
optimizer update digests, and all evaluation records. On the same single A6000,
the graph was **4.15×** faster in steady throughput and **2.99×** faster by
full-case wall time versus dynamic eager. That dynamic comparison failed its
strict evaluation-record gate because of floating-point likelihood drift.
The workload is synthetic and runs rollout then learning on one device.

Run `python3 docs/decode-graph/verify.py` to audit the frozen evidence offline.
The study includes the exact source snapshot and GPU rerun commands.

The [GSM8K rollout pilot](docs/gsm8k-rollout/README.md) extends that runtime
comparison to human-authored math prompts. Across nine single-A6000 cases,
CUDA Graph achieved 4.15× median steady accepted-token throughput versus dynamic
eager and 4.55× versus same-cache static eager. The frozen answer-format check
yielded zero rewards and zero effective updates. Run
`python3 docs/gsm8k-rollout/verify.py` for the offline audit.

The [GSM8K backend selector study](docs/gsm8k-selector/README.md) compared
explicit and TorchInductor-managed CUDA Graph replay. Explicit finished
2.48–2.58 s sooner across both orders at 32 updates. On a fresh 64-update
workload, managed finished 11.64 s sooner in one managed-first pair. A frozen
decode-budget rule predicted the faster observed backend in both workloads.

## Run locally

The CPU fixture runs without a GPU or model download.

```bash
bash scripts/bootstrap.sh
```

The bootstrap uses Python 3.10/3.11, an isolated environment and pinned CPU
dependencies. For the dependency-free store/fault tests alone:

```bash
python3 -m unittest discover -s tests -p test_store.py -v
python3 -m unittest discover -s tests -p test_scheduling.py -v
```

```mermaid
flowchart LR
  C[Coordinator: immutable run + version] --> Q[(SQLite WAL bounded jobs)]
  Q --> W[Frozen rollout process]
  W --> D[(Durable token IDs + behavior logprobs)]
  D --> A[Exact-version admission]
  A --> L[Learner: accumulate gradients]
  L --> B[Full-batch barrier: one optimizer step]
  B --> P[Atomic model + optimizer checkpoint]
  P --> C
```

## Policy and recovery

- Each generation has an immutable version and weight hash. Sampling and
  differentiable scoring use the same eager, full-prefix forward path,
  temperature 1 and no dropout. Arithmetic runs sample the full vocabulary up
  to EOS or the cap. The original digit experiment uses eight-digit support.
- REINFORCE minimizes `-sum_i reward_i * sum_t logprob_it / batch_size`.
  The zero-baseline objective uses terminal reward and includes every sample.
  Arithmetic reward is the exact integer on the first nonempty line. The
  original digit task rewards the fraction of matching digits.
- All trajectories in an update use the current frozen version. Overlap starts
  backward on ready trajectories while the same-version worker finishes. The
  optimizer changes weights once, only after the complete batch. Maximum lag is
  zero; stale policy IDs are rejected.
- A bounded queue counts queued, leased and completed-but-unaccepted jobs.
  Sample IDs derive from run, policy and request key. Leases carry retry fencing
  tokens. Completion is durable before acceptance; exact duplicates are harmless,
  conflicting duplicates and late attempts fail.
- Data-plane acceptance is exactly once. Learner recovery rolls back to the last
  atomic model/optimizer checkpoint and replays that batch in original order,
  including already accepted evidence. Acceptance alone never means an optimizer
  step committed. The checkpoint records consumed sample IDs.

See [objective and sources](docs/objective-review.md). A numerical equality gate
checks actual behavior probabilities; matching weights alone is insufficient.

## Original GPU experiment

The [A6000 reproduction instructions](docs/natural-a6000/README.md#rerun-on-two-gpus)
cover the newer variable-length workload. For the original experiment, real GPU
reproduction requires an authorized idle allocation, Linux, and the
measured dependency lock. Use local disk for SQLite WAL, not a network home
filesystem. Project locks coordinate only this project's runs. No service ports
are opened; the inference worker is a local process.

```bash
# Install into a new isolated GPU environment.
python3 -m venv .venv
.venv/bin/python -m pip install -r configs/requirements-gpu.txt
# One GPU is supported; two allow separate learner/rollout devices.
ROLLOUT_GPUS=0,1 PYTHON=.venv/bin/python bash scripts/run_matrix.sh work/comparison
```

[Training manifest](configs/experiment-hf.json) and
[serving manifest](configs/serving.json) are fixed before comparisons. Three
training seeds use the same model, samples/update, token budgets and devices in
both arms; order reverses for the middle seed. Serving repeats reverse order too.
The serving predictor sees class priors and advertised budgets, never realized
completion lengths. Exact-budget constrained tasks make this a budget-aware
queue experiment; it does not establish prediction accuracy on natural-language
EOS lengths. FIFO is a work-conserving fair arrival-order baseline. Length-aware
aging cannot preempt a running long request.

Crash demonstration (fresh output directory):

```bash
python3 -m rollout_plane.train --output work/fault --updates 1 --fault-after-completion 1
# Expected failure: owned rollout process receives SIGKILL after durable staging.
python3 -m rollout_plane.train --output work/fault --updates 1 --resume
python3 -m unittest discover -s tests -p test_train.py -v
```

The test verifies that resumed training produces the same final weights and
evaluation as an uninterrupted run. Store tests additionally kill a process
between generation and durable staging, expire its lease and fence late retries.
This covers process death on a retained local disk, not host/disk loss.

Measurement and limitations: `learner_sample_wait_s` measures host waiting for
samples, including worker startup in the synchronous arm; it is not a CUDA idle
counter. Guard telemetry separately samples device utilization with a nominal 500 ms sleep plus query overhead.
Per-update compute windows exclude checkpoint writes; total training wall time
includes startup, hashing and checkpointing. Serving traces expose actual enqueue,
dispatch, first-token and completion times; unavailable prefill timings stay null.
The slow full-prefix path intentionally prioritizes numerical auditability. It
does not implement vLLM/SGLang continuous batching or claim optimized inference
throughput. There is no measured backend incompatibility claim: those engines
have not been integrated into this experiment.

The serving comparison is a tradeoff: short-request mean TTFT fell from 2.75 s
to 0.82 s, while long-request mean TTFT rose from 2.43 s to 3.39 s. Overall p95
and throughput did not improve. These are exact-budget constrained tasks.

Original code is MIT; external dependencies and model
attribution are in [THIRD_PARTY.md](THIRD_PARTY.md).

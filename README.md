# Barrier Rollout Plane

A three-seed run on two RTX 2080 Ti GPUs measured **19.9% higher accepted
training-token throughput** with within-batch overlap: **2.277 → 2.730 tokens/s**.
Every paired run produced identical rollout token/probability evidence, final
weights and evaluation. A real pretrained-worker SIGKILL recovered without
duplicate acceptance. [Findings, tradeoffs and limits](docs/findings.md) and
[raw compact evidence](docs/measured-v1/results.json) make these claims auditable.

A small, auditable rollout data plane connects durable inference jobs to real
LoRA updates. It asks how much training can overlap a mixed short/long rollout
batch while preserving a strict policy-version contract, and whether observable
output budgets help a nonpreemptive serving queue.

This is a single-host systems experiment, not a training framework. The real
pretrained backend is pinned SmolLM2-135M-Instruct with PEFT q/v LoRA. A separate
tiny task-specific Transformer supplies fast CPU contract tests. Neither backend
claims general reasoning improvements.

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

Policy invariants:

- Each generation has an immutable version and weight hash. Sampling and
  differentiable scoring use the same eager, full-prefix forward path, temperature
  1, normalized eight-digit support, no dropout, and no KV cache.
- REINFORCE minimizes `-sum_i reward_i * sum_t logprob_it / batch_size`.
  The terminal reward is the fraction of digits matching a deterministic copy
  or modular-count task. Baseline is zero. No reward-dependent filtering occurs.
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

Real GPU reproduction requires an authorized idle allocation, Linux, and the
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

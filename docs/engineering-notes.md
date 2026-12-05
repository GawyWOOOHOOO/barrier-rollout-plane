# Engineering choices and audit boundaries

## Why this objective and backend

The experiment uses a minimal trajectory REINFORCE estimator rather than a new
PPO/GRPO framework. PyTorch autograd computes the estimator; PEFT implements LoRA;
Transformers loads the pinned public model. There is no value network, repeated
optimization epoch, reward-dependent sample filter, current-batch reward
normalization, stale-policy importance weighting or optimizer step before the
generation barrier. The deliberately small objective makes every behavior-policy
probability and every accepted trajectory inspectable.

The eight-digit distribution is normalized after restricting the model's output
support. Both rollout and learner use this actual sampling distribution. These
are not full-vocabulary language-model probabilities. Each trajectory receives a
deterministic terminal reward equal to the fraction of correct digits. The loss
sums token log probabilities and divides by the number of trajectories. Dividing
each trajectory's loss by its length would change the selected objective.

The frozen evaluation grid contains both tasks, all eight input digits and both
response lengths, with separate fixed sampling seeds. It measures these narrow
tasks on a stable grid. Its prompt combinations can also appear during training;
it is not a claim about held-out reasoning, novel tasks or language quality.

The pretrained GPU backend uses FP16 base weights, FP32 trainable q/v LoRA
parameters and eager full-prefix forward passes. Generation has no gradients;
scoring retains gradients. Both use eval mode and no cache. A predeclared
log-probability tolerance fails closed, and actual maximum error is exported for
every update. Parameter identity alone is not numerical-parity evidence.

Using the same forward shapes makes probability auditing straightforward, at a
substantial cost in repeated prefix computation and small batch kernel launches.
The benchmark retains that cost in both arms. An optimized engine and KV cache
are the next integration step, requiring a separate probability-parity or
importance-correction contract. vLLM/SGLang have not been tested in this trainer;
there is no claim of an observed incompatibility. In particular, this repository
does not inherit the vLLM scheduler benchmark's compatibility evidence for this
new LoRA training path.

## What overlap means

For update k, one rollout process loads immutable weights k and generates the
entire fixed batch. The learner holds the same weights k. In the synchronous arm
it waits for that process to finish. In the overlap arm it starts accumulating
gradients when the next trajectory in the fixed consumption order is durable.
Both arms perform one identical optimizer step after the complete batch. No work
from k is consumed after the k-to-k+1 step. Retry seeds belong to sample requests,
so worker scheduling cannot resample a favorable response or alter RNG order.

This is within-batch overlap, not continuous asynchronous training with stale
policies. Long requests are not preempted. A fresh rollout process per update is
intentionally simple but exposes startup and checkpoint-load overhead. Compact
operator evidence from scripts/profile_step.py and measured update timings should
guide a future persistent-worker/cached-forward implementation; speed claims
must be measured again after such a change.

## Recovery protocol

The system assumes one learner/coordinator for a run and a retained local disk.
SQLite WAL is unsuitable for a network filesystem. Queue capacity includes
queued, leased and completed-but-unaccepted samples; accepted evidence remains
on disk for audit, so bounded admission is not bounded historical storage.
Lease expiration uses the single host's wall clock. No distributed-clock or
multi-coordinator failover guarantee is provided.

| Failure boundary | Defined outcome | Evidence |
| --- | --- | --- |
| Worker dies after generation, before staging | Lease expires; deterministic sample ID retries with new fencing token | Actual spawned SIGKILL store test |
| Old worker returns after retry | Old token cannot stage a late completion | Expiration/late-completion test |
| Worker dies after durable staging, before coordinator confirmation | Original payload survives; no regeneration required | Actual worker SIGKILL and fault_demo.py |
| Exact completion or acceptance repeated | Idempotent no-op; one acceptance event | Store tests and durable event audit |
| Duplicate contains conflicting evidence | Reject immutable evidence change | Store test |
| Wrong run or expected policy ID | Reject admission | Exact-policy test |
| Learner replays an unfinished batch | Restore model and optimizer at last barrier; replay complete batch in original order, including accepted evidence | End-to-end recovered/uninterrupted final-weight equality test |

Data-plane acceptance and optimizer commitment are separate events. The durable
checkpoint contains model state, optimizer state, next update, history and sample
IDs. File and containing directory are synchronized around atomic replacement.
Recovery reads that checkpoint as the authority for committed learner steps.
This avoids pretending that a SQLite acceptance transaction also commits GPU
optimizer state. Worker recovery is an explicit fail-closed restart with --resume,
not a transparent high-availability service. Host/disk loss is outside scope.

## Measurement boundaries

- Training wall spans the update loop, including per-update worker startup,
  checkpoint loading, hashing and checkpoint writes. Initial model load, initial
  checkpoint and initial/final evaluation are excluded; run wall includes them.
- Compute windows start before worker creation and end after optimizer work,
  before final policy hashing/checkpoint writes. They are not total throughput.
- Host sample wait is time blocked for evidence or worker completion. It is not
  a CUDA idle counter. NVML utilization is separately sampled with a nominal 500 ms sleep plus query overhead across
  the whole process, including loading and evaluation; brief gaps may be missed.
- Serving timing starts after load/hash and one fixed maximum-budget warmup.
  Offered arrival times are fixed independently of service completion. Token
  timestamps are synchronized host observations, not kernel timestamps. Prefill
  stages unavailable from this backend stay null.
- The serving predictor sees declared request class and output cap. With forced
  exact-budget responses, this tests budget-aware dispatch; there is no learned
  output-length predictor and no claim about natural EOS distributions. Aging
  provides dispatch-opportunity fairness, not a wall-clock starvation bound.

The GPU guard checks selected devices for idle memory/utilization and an empty
compute-process list before launch, using a bounded settling interval. Its locks
coordinate project runs, not unrelated users. Recorded device observations do
not establish CPU, storage, thermal or continuous GPU exclusivity on a shared
host. Three seeds/repeats are descriptive evidence, not a significance test.

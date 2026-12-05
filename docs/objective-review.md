# Frozen-policy rollout and update contract

This note evaluates the proposed objective and execution contract; measured parity and performance must come from run evidence. Sources were checked on 2026-12-05.

## Objective

For a fixed prompt distribution, let a trajectory `y` contain every sampled output token, including a sampled termination token when applicable. For update `k`, sample `N` trajectories from the frozen policy `pi(theta_k)` and maximize expected deterministic task reward:

```text
J(theta) = E[x, y ~ pi(theta)(.|x)] R(x,y)
L_k(theta) = -(1/N) sum_i (R_i - b_i)
                         * sum_t log pi(theta)(y_it | x_i,y_i,<t)
theta_(k+1) = optimizer_step(theta_k, grad L_k(theta_k))
```

The score-function estimator follows [Williams, *Simple statistical gradient-following algorithms for connectionist reinforcement learning*, May 1992](https://link.springer.com/article/10.1007/BF00992696). PyTorch documents the corresponding sampled-action/log-probability implementation in its [REINFORCE example](https://docs.pytorch.org/docs/2.6/distributions.html#score-function). This is a minimal policy-gradient objective, not PPO or GRPO.

Our derivation: summing trajectory log probabilities gives `grad log pi(y|x)`, so reward-weighted gradients estimate `grad J`. Divide by the fixed number of trajectories, not their token counts; a token mean would reweight mixed-length requests. Treat rewards and baselines as constants during differentiation. Use `b_i=0`, a deterministic prompt-only baseline, or a baseline frozen from earlier updates. A baseline must not depend on the sampled action conditional on its prompt/history. A current-batch reward mean includes each sample's own reward and scales this estimator by `(N-1)/N`; use a properly independent/leave-one-out construction if that estimator is intended. Reward normalization and clipping require separate justification.

## What may overlap

Generate the entire batch under one immutable policy identifier. As each completed trajectory becomes durable, recompute its log probabilities on the learner and accumulate its `1/N` gradient contribution. The learner's weights, optimizer state and rollout replica weights remain unchanged throughout the batch. Apply exactly one optimizer update after all `N` fixed sample IDs have contributed once. Clear gradients before the next batch and publish the next policy only after the update/checkpoint succeeds.

This preserves the algebraic batch objective while allowing the backward pass for short responses to overlap generation of long ones. Floating-point accumulation order can still change final weights; use the same sample order when comparing arms, or quantify the difference. No next-policy generation is permitted before publication. Retry a failed sample with its immutable request seed; do not preferentially drop slow, failed, low-reward or zero-reward outcomes. A process restart must not apply a partial gradient batch as a complete update.

On two GPUs, dedicate the same learner and rollout devices to both synchronous and overlapped arms. On one GPU, interleaving can overlap CPU work and expose contention; it does not demonstrate concurrent-device speedup. Two CPU workers validate process/fault behavior, not GPU scaling.

## Numerical admission gate

[Miles' on-policy article](https://miles.radixark.com/blogs/true-on-policy-rl-bit-exact-rollout-and-training-with-sglang-and-miles), published 2026-11-23, distinguishes stale weights from numerical differences at equal weights. Its bit-exact result relies on controlled kernels and arithmetic, so this project must not inherit that claim merely by sharing model weights.

Record the actual sampling distribution: model/checkpoint hash, precision, temperature, any token mask, sampled token IDs and their behavior log probabilities. Full-distribution sampling at temperature one avoids an extra correction. If masking or another temperature is used, the learner must score that same distribution. Top-k/top-p sampling scored with unmodified model probabilities violates this contract.

Use identical per-token prefix shapes, attention masks, cache setting and forward implementation for rollout and gradient replay. Disable dropout and other training-only randomness with `eval()` on both replicas; keep autograd enabled for learner replay. Compare every recomputed token log probability with recorded behavior evidence **before** its gradient contributes. Record mismatch extrema and fail admission outside a tolerance frozen in the manifest. A nonzero tolerance provides an approximate numerical check, not proof of exact unbiasedness. PyTorch explicitly [limits reproducibility guarantees across versions, platforms and CPU/GPU](https://docs.pytorch.org/docs/2.6/notes/randomness.html); matched seeds alone are insufficient.

## Staleness, recovery and attribution

Admission requires the exact current run and policy IDs, valid fenced lease, complete payload and unique sample ID. Target version lag is zero; old-policy completions are rejected rather than silently corrected. [verl's V1 async trainer documentation](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html), last updated 2026-12-03, describes explicit staleness bounds, bounded outstanding work and recovery of unfinished requests. It is an engineering reference; its asynchronous PPO semantics are not the objective implemented here.

This note and the objective derivation are original prose. Linked documentation and research inform the design; no upstream trainer code is copied here. Runtime dependencies retain their own licenses, which must be inventoried with the implemented model and backend. This review does not establish license compatibility for code or weights not yet selected.

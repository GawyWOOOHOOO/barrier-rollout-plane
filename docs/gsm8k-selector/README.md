# Choosing a CUDA Graph backend by decode budget

Two matched GSM8K workloads favored different CUDA Graph backends on RTX A6000. Explicit replay finished 2.58 s sooner with managed replay first and 2.48 s sooner with explicit replay first at 32 timed updates. On a fresh 64-update workload, TorchInductor-managed replay finished 11.64 s sooner in the managed-first pair. A frozen decode-budget rule picked the faster observed backend in all three pairs.

| Timed updates | Order | Predicted managed − explicit | Observed managed − explicit | Faster backend |
| ---: | --- | ---: | ---: | --- |
| 32 | Managed first | +1.91 s | +2.58 s | Explicit |
| 32 | Explicit first | +1.91 s | +2.48 s | Explicit |
| 64 | Managed first | −12.66 s | −11.64 s | Managed |

The 64-update result has one admitted order. An explicit-first attempt stopped at resource admission before CUDA work. The 32-update control used one pair per order on the same card. The two horizons also use different question sets, so the between-workload comparison cannot isolate update count. The within-pair checkpoints show the longer workload's measured training crossover.

## Forecast

The rule forecasts managed-minus-explicit wall time from the setup premium, savings per decode call, and for full-case forecasts the final-phase gap. Each coefficient is the median of the corresponding estimates from four earlier 48-update pairs. The planned call count is the upper bound of `(training token cap − 1) × timed updates`. One width-eight forward covers each decode step, and prefill supplies the first sampled token. With cap 128 and 64 updates, the forecast used 8,128 calls. Both completed arms used 8,107. Choose managed if the predicted gap is negative.

The frozen forecast put the first setup-inclusive training crossover at update 38. Managed first pulled ahead at update 40 and stayed ahead. On the 64-update pair, the selector, always-managed, and the older rule that chose managed starting at update 26 all tied the fastest observed backend. Always-explicit added 11.64 s. At 32 updates, the selector tied always-explicit and the other two rules added 2.58 s or 2.48 s, depending on order. These are descriptive comparisons against the faster backend within each measured pair.

## Timing and paired correctness

| 64-update arm | Setup through warmup | Timed training | Generation within training | Evaluation | Full wall | Accepted training tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Managed | 27.82 s | 161.81 s | 127.29 s | 2.93 s | 192.56 s | 313.78 |
| Explicit | 10.13 s | 190.47 s | 155.90 s | 3.60 s | 204.20 s | 266.57 |

The experiment used Qwen3-0.6B in FP32, width-eight rollouts, LoRA with Adam, and the same deterministic KV writes in both arms. The managed arm ran in a fresh process with retained compiler artifacts and a verified FX cache hit. Full wall includes process setup, warmup and evaluation after admission. Passive cooldown between released runs is outside the timer. These timings apply to the retained-cache regime. Both arms started within 2 °C of each other, with no thermal slowdown flags in sampled telemetry. Software power limiting was common in both arms.

The longer workload used 520 training questions, including warmup, and eight official test questions disjoint from the recorded prior workload inventory. Both arms accepted the same 50,773 timed tokens and matched sampled trajectories, rewards, and all 65 adapter and Adam state digests. Independent CPU checks rehashed the saved final tensors. Maximum paired training log-probability drift was 4.29e-5 against the 5e-4 replay tolerance. Both arms took 59 effective timed updates, scored 171/512 on timed samples and 3/8 on the fixed evaluation. The accuracy is a parity check for this workload.

## Verify the published evidence

Run `python3 docs/gsm8k-selector/verify.py` from the repository to recompute the calibration medians, backend choice, predicted and observed gaps, crossover and phase arithmetic from [aggregate evidence](evidence.json). This check uses only the Python standard library. Trajectory and tensor parity were audited on the original private run artifacts. The published aggregates independently support the timing calculations.

Codex implemented the selector and experiment tooling and ran the benchmark and audits under Sibo Tao's direction.

**Your review.** Compare the +1.91 s and −12.66 s frozen predictions to the corresponding observed gaps and check the 64-update sign change between checkpoints 39 and 40. The longer conclusion rests on the managed-first pair. [Aggregate timing and calibration inputs](evidence.json)

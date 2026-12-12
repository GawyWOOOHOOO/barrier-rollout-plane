# Natural-length rollout overlap on two RTX A6000s

All three seed pairs met the natural-length gate and favored overlap on training TPS.

Training TPS improved in 3/3 pairs (median overlap/sync 1.081×). Full-run TPS improved in 3/3 pairs (median 1.065×). These are descriptive ratios from three paired runs.

Both arms used the same cap of 40 and accepted 20 samples per run across five exact-policy optimizer barriers. All recorded sample delays, version lags, drops and duplicate acceptances were zero. Each pair matched trajectory and behavior evidence, per-barrier and final weights, final optimizer state, and initial and final evaluation rows exactly.

| Seed | Arm | Accepted tokens | Train s | Full s | Train tok/s | Full tok/s | Host sample wait s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 53 | sync | 738 | 270.640 | 335.552 | 2.727 | 2.199 | 66.694 |
| 53 | overlap | 738 | 249.638 | 314.720 | 2.956 | 2.345 | 44.972 |
| 67 | sync | 702 | 260.066 | 323.536 | 2.699 | 2.170 | 65.487 |
| 67 | overlap | 702 | 244.824 | 308.326 | 2.867 | 2.277 | 47.336 |
| 79 | sync | 755 | 276.909 | 341.914 | 2.727 | 2.208 | 68.154 |
| 79 | overlap | 755 | 256.090 | 321.116 | 2.948 | 2.351 | 46.203 |

| Seed | Train TPS ratio | Full TPS ratio | Distinct lengths | EOS / cap stops | Length gate | Eval reward initial → final |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 53 | 1.084× | 1.066× | 5 | 4 / 16 | pass | 0.750 → 0.750 |
| 67 | 1.062× | 1.049× | 6 | 7 / 13 | pass | 0.750 → 0.750 |
| 79 | 1.081× | 1.065× | 6 | 5 / 15 | pass | 0.750 → 0.750 |

Accepted token-length counts by stop reason (one entry per pair)

- Seed 53 — EOS 16×1, 22×1, 26×1, 34×1, cap 40×16
- Seed 67 — EOS 15×1, 20×1, 26×2, 30×2, 35×1, cap 40×13
- Seed 79 — EOS 22×1, 28×1, 30×1, 37×1, 38×1, cap 40×15

| Seed | Arm | Learner model load s | Initial eval s | Final eval s | Backward before final generation end s |
| --- | --- | ---: | ---: | ---: | ---: |
| 53 | sync | 2.667 | 30.288 | 30.162 | 0.000 |
| 53 | overlap | 2.770 | 30.298 | 30.036 | 65.451 |
| 67 | sync | 2.727 | 30.614 | 28.010 | 0.000 |
| 67 | overlap | 2.635 | 30.796 | 28.098 | 48.228 |
| 79 | sync | 2.720 | 30.268 | 29.980 | 0.000 |
| 79 | overlap | 2.800 | 30.250 | 29.973 | 56.628 |

Training wall starts after initial evaluation and checkpoint creation. It includes worker spawn and model loads, rollout, backward, optimizer steps, checkpoint writes and worker teardown. Full wall is timed inside the trainer invocation through final evaluation, before result JSON write. Both TPS measures use accepted training completion tokens, including sampled EOS.

Sample wait measures time the learner host spent waiting for staged samples. The backward column clips each host backward interval at the last generation completion in its window. These intervals characterize runtime scheduling. GPU utilization requires device telemetry.

The frozen evaluation checks paired behavior on a small arithmetic task. The clean comparison does not exercise crash recovery. Exact results and audit evidence are in [metrics.json](metrics.json).

The successful guard used two fixed devices for 34.80 minutes
(1.16 device-hours), including dev admission and audits.
Driver 560.35.03, Torch 2.6.0+cu124 and the pinned SmolLM2 revision remained
identical across runs. The device telemetry samples cover that window.
Both devices and all experiment processes were released afterward.

Across the three matched pairs, 16 of 60 distinct training trajectories ended
at EOS and 44 reached the common cap. Lengths ranged from 15 to 40 tokens.
Each arm processed exactly 2,195 accepted training tokens across three seeds.
Held-out exact reward was 6/8 before and after every run.

The result shows that overlap can reduce host sample waiting with natural
response-length variation and no injected delays on this workload. The
earlier straggler study used different prompts, caps and update counts.
The two studies do not measure the isolated effect of removing injected delays.

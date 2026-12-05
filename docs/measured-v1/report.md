# Measured comparison

All rows below come from the validated complete matrix. Three seeds/repeats are descriptive evidence, not a statistical significance claim.

## Training

| Arm | Accepted tokens | Training wall (s) | Tokens/s | Host sample wait / compute window | Initial sampled reward | Final sampled reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sync | 1344 | 590.140 | 2.277 | 48.220% | 0.3633 | 0.5521 |
| overlap | 1344 | 492.243 | 2.730 | 35.264% | 0.3633 | 0.5521 |

Training wall includes per-update worker creation, checkpoint loading, hashing and checkpoint writes. Initial/final evaluation is excluded from training wall and included in run wall. Compute-window timing excludes final hash/checkpoint writes. Host sample waiting includes startup and is not measured GPU idle time.

| Seed | Overlap / sync throughput | Final weights equal | Evaluation equal | Rollout evidence equal |
| --- | ---: | --- | --- | --- |
| 17 | 1.2109 | True | True | True |
| 29 | 1.1980 | True | True | True |
| 43 | 1.1881 | True | True | True |

## Serving

Same frozen offered requests and per-request seeds; only dispatch policy changes. Loading and one fixed warmup are outside the measured interval. The predictor uses declared classes and output budgets. These exact-budget constrained tasks do not test natural-language output-length prediction.

| Repeat | Policy | Tokens/s | p95 TTFT (s) | p95 completion latency (s) | Failures |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | fifo | 14.055 | 4.6069 | 5.1031 | 0 |
| 0 | length_aging | 13.998 | 4.6319 | 5.1299 | 0 |
| 1 | fifo | 13.995 | 4.6332 | 5.1316 | 0 |
| 1 | length_aging | 14.088 | 4.5927 | 5.0876 | 0 |
| 2 | fifo | 14.017 | 4.6235 | 5.1209 | 0 |
| 2 | length_aging | 13.950 | 4.6530 | 5.1529 | 0 |

Individual traces, cohorts, every update and per-run runtime are retained in results.json. Training token/probability evidence is in training-samples.json.gz. All source evidence files are SHA-256 identified without exporting source host paths.

Telemetry uses a nominal 500 ms sleep plus query overhead across loading, evaluation and training; raw offsets retain the actual cadence. Sampled zero-utilization fraction is a coarse device observation, not continuous utilization or learner idle time; short gaps can be missed. The advisory GPU lock does not reserve hardware against unrelated lab users.

The backend uses eager Transformers with full-prefix recomputation and a process per training update. It does not establish optimized vLLM/SGLang throughput, continuous batching, multi-node scale, or general reasoning improvements. The SQLite lease tests cover retained local disk and process death, not host/disk loss.

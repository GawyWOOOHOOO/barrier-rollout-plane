# Width-eight Qwen3 CUDA Graph rollout study

CUDA Graph decode delivered **4.15× median steady training throughput** and **2.99× median full-case wall speed** versus tuned dynamic eager in a single-A6000 sequential rollout and learner loop. The comparison against static eager isolates capture and replay on the same cache shape. It yielded **4.52× median steady throughput**.

| Seed | Timed accepted tokens/s, dynamic / static / graph | Timed generation seconds, dynamic / static / graph | Full case seconds, dynamic / static / graph |
| --- | ---: | ---: | ---: |
| 131 | 57.92 / 53.62 / 242.22 | 28.98 / 31.39 / 6.13 | 65.24 / 69.68 / 21.66 |
| 137 | 66.19 / 58.78 / 274.95 | 25.20 / 28.49 / 5.34 | 63.00 / 69.34 / 21.04 |
| 139 | 66.17 / 61.03 / 272.34 | 24.35 / 26.47 / 5.19 | 63.73 / 68.04 / 21.37 |

Every graph case captured once. The capture took 0.23–0.27 seconds and its three device warmup forwards took 0.28–0.29 seconds. Both costs stay in the warmup and full-case intervals. The two steady updates cover rollout generation, durable staging and acceptance, learner work, checkpoint persistence and journal flushes. Full-case timing also includes model load, the warmup update and the final evaluation.

## Exactness

Graph and static eager matched all 72 sampled trajectories and behavior log-probability vectors, all nine adapter and Adam update digests and all evaluation records. Graph and dynamic eager matched all 72 sampled token sequences, stops and decoded text, and all nine update digests. Ten of 72 likelihood vectors were byte-equal across those cache shapes. The largest aligned training log-probability difference was 0.00002253, within the frozen 0.0005 replay tolerance.

The strict preregistered practical-win gate rejected the graph-versus-dynamic comparison because the validator requires identical evaluation records including float likelihoods. Evaluation tokens, stops, text and reward matched for all 24 responses, with 8/8 exact answers in each case. Evaluation likelihood differences reached 0.00001073. This is a measured speedup with documented numerical drift across cache shapes. The static-versus-graph comparison preserves bit-exact behavior evidence on the tested samples.

Each case made two effective timed updates. The independent CPU check rehashed the actual final adapter and Adam tensors and matched all nine receipts to the journals. It also checked every queued request and accepted payload against the original task ID, policy ID, seed and ordinal.

## Scope and resources

The captured region is the single-token model forward with static KV, attention mask and cache-position tensors. Prefill, sampling, evaluation and teacher-forced scoring are eager. The experiment uses width eight in every arm, pinned Qwen3-0.6B with FP32 LoRA, Torch 2.6.0+cu124, Transformers 4.51.3 and PEFT 0.15.2. Each arm saw 24 fresh training prompts and eight disjoint evaluation prompts. It measures the decode path inside a sequential one-device training harness.

The separate smoke and nine-case study occupied one RTX A6000 for approximately 44 and 487 guard seconds. Peak sampled device memory across the entire study was 13,482 MiB. The device was released at 2 MiB with zero live compute contexts. The results do not attribute the earlier unclassified profiler interval wholly to launch overhead.

## Reproduce and audit

Run `python3 docs/decode-graph/verify.py` from the repository root with Python 3.10 or later. The audit uses the standard library and runs offline without a GPU or model download. It verifies checksums, regrades smoke and study cases, regenerates the timing and parity summaries, checks acceptance journals and checks previously recorded CPU checkpoint receipts against the journals. The evidence includes the receipts and acceptance databases. Model weights and Adam tensors are omitted. `source-1029491.tar.gz` contains the pinned runtime and guarded runner. The source model file digests are `raw/model-sha256.json` and the frozen manifest is `manifest.json`. See [the protocol](protocol.md). The device fingerprint uses one replacement value in all exported records to preserve same-device comparisons without disclosing the original device identifier.

### Rerun on an A6000

Use Linux x86-64 with a permitted idle RTX A6000 and a clean, writable local filesystem. The measured runtime was CPython 3.10.12 with NVIDIA driver 560.35.03. Prepare an isolated interpreter using the archive's `configs/requirements-gpu.txt` and the matching Torch 2.6.0+cu124 wheel. Download [Qwen3-0.6B at the frozen revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) and verify the snapshot files against `raw/model-sha256.json`. Both stages run offline with the same physical GPU. Point `MODEL_DIR` and `PYTHON_BIN` at absolute paths before running the commands.

```bash
mkdir decode-run
tar -xzf docs/decode-graph/source-1029491.tar.gz -C decode-run
cd decode-run
export MODEL_DIR=/absolute/path/to/verified/model
PYTHON_BIN=/absolute/path/to/isolated/python
GPU_INDEX=0  # Set to your permitted idle A6000 index.

"$PYTHON_BIN" scripts/pipeline_launch.py --phase decode-smoke --python "$PYTHON_BIN" --permitted "$GPU_INDEX"
SMOKE_DIR=$("$PYTHON_BIN" -c 'import json; s=json.load(open("decode-smoke-status.json")); assert s["stage"]=="complete"; print(s["run"])')
PYTHONPATH=. "$PYTHON_BIN" scripts/audit_decode.py "$SMOKE_DIR" > smoke-admission.json
"$PYTHON_BIN" -c 'import json; assert json.load(open("smoke-admission.json"))["admit"]'
DECODE_GATE="$PWD/smoke-admission.json" "$PYTHON_BIN" scripts/pipeline_launch.py --phase decode-study --python "$PYTHON_BIN" --permitted "$GPU_INDEX"
STUDY_DIR=$("$PYTHON_BIN" -c 'import json; s=json.load(open("decode-study-status.json")); assert s["stage"]=="complete"; print(s["run"])')
PYTHONPATH=. "$PYTHON_BIN" scripts/audit_decode.py "$STUDY_DIR" --gate smoke-admission.json > study-metrics.json
```

The source archive preserves the benchmark runtime at `1029491cba0d2602b40bdcc5a4a4f91b015ae889`. For the central implementation, inspect `rollout_plane/decode_graph.py` and `scripts/decode_study.py` after extraction.

The local pinned CPU suite passed 96 of 98 tests, with two CUDA-only tests skipped. The guarded smoke ran and passed both tiny-Qwen cases including CUDA Graph replay, static cache reset and adapter updates.

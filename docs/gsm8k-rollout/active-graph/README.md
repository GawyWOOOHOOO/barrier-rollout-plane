# Active-update GSM8K CUDA Graph comparison

This study compares one-token CUDA Graph replay with static eager at width eight under the same Qwen3-0.6B FP32 model, sampler, cache, LoRA and Adam configuration on one RTX A6000. Each case starts from a fresh process and includes one warmup and two timed barriers. Both arms use 24 fresh official TRAIN questions for updates and eight separate official TEST questions for post-run evaluation. The evaluation has no pre-update measurement. Repeated seeds share one fixed question set.

All three amended pairs met the frozen decision rule. CUDA Graph delivered **3.98× median steady accepted-token throughput** and **3.16× median full-case wall speed** versus eager execution of the same static KV-cache forward. Both arms made two effective timed updates in every pair.

| Seed | Arm order | Steady accepted tokens/s, static / graph | Full case seconds, static / graph | Steady / full ratio |
| --- | --- | ---: | ---: | ---: |
| 149 | Static, graph | 55.32 / 223.18 | 80.32 / 24.94 | 4.03× / 3.22× |
| 151 | Graph, static | 57.69 / 229.54 | 78.97 / 25.01 | 3.98× / 3.16× |
| 157 | Static, graph | 56.72 / 225.29 | 80.29 / 25.43 | 3.97× / 3.16× |

Warmup took 18.65–18.93 seconds for static eager and 5.36–5.45 seconds for graph. Graph capture took 0.23–0.27 seconds per case, plus 0.27–0.28 seconds of capture warmup forwards. Both costs stayed in the full-case interval. The timed interval includes rollout generation, learner work and durable acceptance and checkpoint writes.

The arms matched all **72 sampled and 24 evaluation records**, including token IDs, stops, decoded text, rewards and per-token log-probabilities. Gradient norms and all nine barrier-level adapter and optimizer digests matched across paired cases. Each case had 24 unique accepted rollouts at zero policy lag. Maximum same-policy replay error was 0.00014114 against a 0.0005 bound. A CPU reload rehashed all six final adapter and Adam checkpoints and found nonzero Adam second moments in each. Seed 157 had zero warmup reward in both arms, followed by positive reward and effective updates at both timed barriers.

All six cases answered 1 of 8 official TEST questions correctly. The aligned parseable counts by seed were 4/8, 3/8 and 3/8 in each arm. These post-update observations compare the two implementations under the same workload. These evaluation results establish parity for the observed cases.

## Protocol and operational amendment

The [frozen protocol](protocol.md) assigns static then graph for seeds 149 and 157 and graph then static for seed 151. The decision requires all three measured pairs, both arms with effective updates, exact parity and at least 1.10× steady throughput and 1.03× full-wall speed for graph in each pair.

An initial static process exited with a cache-capacity check before any complete case. The frozen-input tokenizer preflight found one 194-token prefix. A 192-token rollout cap requires 385 static slots, so both arms use 512 positions in the amended runtime. Only cache capacity changed. The [original manifest](manifest.json), [amended manifest](runtime-manifest.json) and [preflight lengths](cache-capacity.json) preserve that change. The failed attempt contributes no performance measurement. The three completed guards used 330.4 seconds in total and released the same device after each pair.

## Audit and reproduce

From the repository root, use Python 3.10 or later for the public offline audit.

```bash
python3 docs/gsm8k-rollout/active-graph/audit_release.py
```

The release retains sanitized sample records and checkpoint receipts. The audit regrades completions, checks accepted-token counts, policy lineage, exact pair parity and the frozen gates. It checks state receipts against journal digests. The original SQLite journals and checkpoint tensors are omitted.

For a fresh run reconstruct the runtime as shown in [the parent study](../README.md#rerun-on-an-rtx-a6000) at the same pinned source revision, `484ebd8424e7a1fcff54f63a8ccb88b95f4ec4e9`. Use the original model snapshot and matching dependencies. From the repository root, set `SOURCE_DIR` to the reconstructed runtime, `OFFICIAL_JSONL_DIR` to the directory containing upstream `train.jsonl` and `test.jsonl`, and `MODEL_DIR` to the pinned model snapshot. GSM8K questions retain the [upstream MIT license](../gsm8k-LICENSE.txt).

```bash
ACTIVE="$PWD/docs/gsm8k-rollout/active-graph"
export PYTHONPATH="$SOURCE_DIR"
"$PYTHON_BIN" "$ACTIVE/freeze.py" --source-dir "$OFFICIAL_JSONL_DIR" \
  --original "$ACTIVE/../manifest.json" --pilot "$ACTIVE/../format-pilot/manifest.json" \
  --out "$SOURCE_DIR/active-manifest.json"
cmp "$SOURCE_DIR/active-manifest.json" "$ACTIVE/manifest.json"
"$PYTHON_BIN" "$ACTIVE/cache_preflight.py" "$ACTIVE/manifest.json" "$MODEL_DIR"
```

Run each paired block under a one-device guard with an authorized idle A6000, only that device visible and a 180-second window. Set `SEED` and a new `PAIR_DIR` for each block and release the device after the two processes finish. The case commands below show the frozen ordering. The final command audits the new pair on CPU against the pinned manifest, checks its SQLite journal and rehashes saved tensors.

```bash
case "$SEED" in
  149|157) arms="static graph" ;;
  151) arms="graph static" ;;
  *) exit 2 ;;
esac
mkdir "$PAIR_DIR"
for arm in $arms; do
  "$PYTHON_BIN" "$ACTIVE/run_case.py" --model-dir "$MODEL_DIR" --seed "$SEED" \
    --arm "$arm" --out "$PAIR_DIR/$SEED-$arm" || exit
done
touch "$PAIR_DIR/matrix-completed"
CUDA_VISIBLE_DEVICES= "$PYTHON_BIN" "$ACTIVE/audit_pair.py" "$PAIR_DIR" --seed "$SEED"
```

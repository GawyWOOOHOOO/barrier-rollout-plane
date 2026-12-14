# GSM8K CUDA Graph rollout pilot

The pilot compares dynamic eager, static eager and one-token CUDA Graph decode at width eight on a single RTX A6000. It uses pinned Qwen3-0.6B and unfiltered, SHA-ranked questions from OpenAI's human-authored GSM8K dataset. Each case includes one warmup and two timed rollout and learner barriers. The graph versus static eager comparison holds the cache shape fixed. The full-case timing includes model startup, graph capture, all barriers and final evaluation.

CUDA Graph delivered **4.15× median steady accepted-token throughput** and **3.10× median full-case wall speed** versus dynamic eager across the three paired seeds. Against the same-cache static eager control, it delivered **4.55× median steady throughput**. Every measured learner barrier had zero gradients. These ratios describe runtime with a live rollout and learner harness under zero-reward conditions.

| Seed | Steady accepted tokens/s, dynamic / static / graph | Full case seconds, dynamic / static / graph |
| --- | ---: | ---: |
| 131 | 54.77 / 50.18 / 227.22 | 73.77 / 79.82 / 23.43 |
| 137 | 61.60 / 54.95 / 250.11 | 68.12 / 75.47 / 22.55 |
| 139 | 58.53 / 52.34 / 242.64 | 72.78 / 80.00 / 23.47 |

Capture took 0.23–0.26 seconds per graph case. The original run yielded seven complete cases before stopping. Both seed-139 eager cases ran in a later allocation on the same physical A6000 with the same runtime. The interrupted partial case was excluded. GPU release was observed after both study allocations. The matched first two seeds ran each triplet within a single block and yielded steady graph-to-dynamic ratios of 4.15× and 4.06×.

## Grading, updates and output parity

The common prompt asked for a final line formatted as `Final answer: <number>`. All 288 responses failed the frozen grader's bare-number format check, and all 27 barriers had zero gradients. All nine cases made zero effective updates. A post hoc parser restricted to explicit final-answer lines found 96 correct angle-wrapped or boxed answers, including 33 of 72 evaluation responses. These counts include repeats across arms and seeds. The post hoc results leave the frozen rewards and timings intact. Natural EOS counts were 60/72 warmup, 132/144 steady and 63/72 evaluation. The remaining responses reached the 192-token cap.

Graph and static eager matched tokens, stops, decoded text and behavior log-probabilities in all 72 sampled and 24 evaluation trajectories. Graph and dynamic eager matched tokens, stops and decoded text in the same comparisons. Maximum aligned log-probability gaps were 0.00002289 for sampled trajectories and 0.00001812 for evaluation. Per-case teacher-forced replay error peaked at 0.00013924, within the frozen 0.0005 replay tolerance. All nine update-state digest comparisons matched for each baseline, and a CPU rehash matched the saved final adapter and Adam tensors in all nine cases. The strict practical-win gate failed because evaluation likelihood vectors differed across cache shapes and the graph cases had zero effective updates.

The [synthetic sequence study](../decode-graph/README.md) separately measured real Adam updates. This pilot extends the runtime comparison to human-authored math prompts. It provides no evidence of a GSM8K training gain or math learning.

A separate [train-only format pilot](format-pilot/README.md) produced effective updates in one dynamic-eager run with a revised prompt, grader and fresh TRAIN rows.

The [active-update comparison](active-graph/README.md) separately tested graph against same-cache static eager on three paired seeds. Both arms made two effective timed updates per seed. Graph delivered 3.98× median steady accepted-token throughput, with exact paired sample, gradient and update records.

## Reproduce and audit

Run the following commands from the repository root with Python 3.10 or later. The offline audit uses only the standard library. It checks the manifest and evidence checksums, validates coverage and capture, independently grades the retained text, checks sampled-token counts and replay bounds, recomputes the pair ratios and validates saved-state receipts against the exported update digests.

```bash
python3 docs/gsm8k-rollout/verify.py
python3 docs/gsm8k-rollout/verify.py --tasks > gsm8k-task-outcomes.csv
```

The [protocol](protocol.md) records the selection, ordering and gates. The [manifest](manifest.json) pins the upstream dataset revision, file digests, per-question ranks and model revision. GSM8K questions are distributed under the [upstream MIT license](gsm8k-LICENSE.txt). The exported cases omit hardware identifiers, original journals and tensors. The offline receipt check compares recorded hashes. It cannot rehash omitted tensors or independently replay the original SQLite contents.

### Rerun on an RTX A6000

Use the isolated runtime, authorized idle GPU, pinned model snapshot and offline execution described in [the original decode study](../decode-graph/README.md). The GSM8K trial used the same model revision, dependency versions and A6000 compute capability. From the repository root, prepare the original reviewed runtime archive and apply the checked GSM8K source delta.

```bash
RELEASE_ROOT="$PWD"
mkdir gsm8k-run
tar -xzf docs/decode-graph/source-1029491.tar.gz -C gsm8k-run
cd gsm8k-run
git apply --check "$RELEASE_ROOT/docs/gsm8k-rollout/runtime.patch"
git apply "$RELEASE_ROOT/docs/gsm8k-rollout/runtime.patch"
cp "$RELEASE_ROOT/docs/gsm8k-rollout/manifest.json" configs/decode-graph.json
sha256sum -c docs/rollout-pipeline/decode-graph.sha256
python3 -m unittest discover -s tests -p test_gsm8k_tasks.py
```

Use the original study's smoke and matrix commands with this working directory. They load the replacement manifest from `configs/decode-graph.json`. The source delta reconstructs the GSM8K changes at source revision `484ebd8424e7a1fcff54f63a8ccb88b95f4ec4e9` from the original study source. The workload was frozen at `deafa8547b5dfd00f0c9e718a59fd1761357b580`. The delta includes the GSM8K manifest builder. Its two inputs are a directory containing the hash-pinned upstream `train.jsonl` and `test.jsonl` files and the original decode manifest before replacement. To rehash the tensors and check the journal from a fresh completed matrix, use the retained `check_saved_state.py` and `check_durable.py` tools against your new run directory. Both require the actual generated artifacts.

```bash
PYTHONPATH=. "$PYTHON_BIN" "$RELEASE_ROOT/docs/gsm8k-rollout/check_saved_state.py" \
  . --run "$STUDY_DIR" > saved-state.json
"$PYTHON_BIN" "$RELEASE_ROOT/docs/gsm8k-rollout/check_durable.py" \
  "$STUDY_DIR" configs/decode-graph.json saved-state.json
```

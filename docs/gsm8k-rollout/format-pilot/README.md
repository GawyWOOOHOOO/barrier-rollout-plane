# GSM8K train-only format pilot

With a revised final-answer instruction and numeric grader, a single dynamic-eager Qwen3-0.6B run produced positive rewards, nonzero gradients and changed LoRA adapters at all three barriers on one RTX A6000. A CPU reload rehashed the saved adapter and Adam tensors and found nonzero Adam second moments. Both timed updates met the frozen effective-update criterion.

| Barrier | Accepted | Parseable | Correct | Gradient norm before clipping |
| --- | ---: | ---: | ---: | ---: |
| Warmup | 8 | 5 | 2 | 9.775 |
| Timed 1 | 8 | 3 | 2 | 8.419 |
| Timed 2 | 8 | 4 | 1 | 8.857 |

The journal contained 24 unique acceptances at zero policy lag. Maximum same-policy replay error was 0.00008393 against a 0.0005 tolerance. The final eight-question diagnostic used separate official TRAIN rows and produced five parseable and two correct answers. It had no pre-update measurement. This is feasibility evidence for optimizer updates with this prompt, grader and data. Learning gains, test generalization and CUDA Graph behavior with positive updates remain unmeasured.

The two timed updates accepted 2,205 completion tokens in 33.97 seconds and the full case took 74.05 seconds including setup, warmup and diagnostic. This is a single observation from seed 131 at width eight, FP32, temperature 0.7 and a 192-token cap. The workload, prompt and grader all differ from the [frozen nine-case runtime study](../README.md), so the timings do not form a paired comparison.

## Protocol

The [manifest](manifest.json) was frozen before GPU execution. Use the original REINFORCE loop and pinned Qwen3-0.6B snapshot and dependencies. The gate requires at least one timed update with a positive reward, nonzero gradient and changed adapter, plus a final checkpoint with nonzero Adam second moments. The final diagnostic uses eight unused official TRAIN rows. The runner writes the diagnostic under the `evaluation` field for compatibility.

The freezer verifies the original manifest and official GSM8K split files, excludes prior task IDs and normalized questions, then excludes official TRAIN questions whose case- and whitespace-normalized text matches a TEST question. It SHA-ranks the remaining TRAIN rows, skips duplicate normalized questions, and takes 24 for updates and eight for the diagnostic. TEST rows are used only for exclusion. The original dataset revision is `3101c7d5072418e28b9008a6636bde82a006892c`. The published questions retain the [upstream MIT license](../gsm8k-LICENSE.txt).

The grader requires an explicit `Final answer:` on the last nonblank line followed by one numeric value on that line. It recognizes decimals, optional signs and currency symbols, properly grouped thousands separators, balanced angle brackets and numeric LaTeX boxes. Units, expressions and placeholders fail the format check. Only terminal message tokens are stripped.

## Audit and reproduce

Run the offline audit from the repository root with Python 3.10 or later.

```bash
python3 docs/gsm8k-rollout/format-pilot/audit.py
```

It regrades 32 actual completions and checks task and sample identities, policy lineage, acceptance counts, times and checkpoint digests against the [original CPU verification receipt](verification.json). The exported observations omit raw token vectors, tensors and the SQLite journal. The audit checks the recorded replay bound and uses the CPU receipt for the saved tensor hashes and Adam second moments.

For a fresh run, reconstruct the runtime as shown in [the parent study](../README.md#rerun-on-an-rtx-a6000) and use its pinned interpreter and verified model snapshot. Set `SOURCE_DIR` to the reconstructed runtime and `OFFICIAL_JSONL_DIR` to the upstream `train.jsonl` and `test.jsonl` directory. From the repository root:

```bash
PILOT="$PWD/docs/gsm8k-rollout/format-pilot"
export PYTHONPATH="$SOURCE_DIR"
"$PYTHON_BIN" "$PILOT/freeze.py" --source-dir "$OFFICIAL_JSONL_DIR" \
  --original "$PILOT/../manifest.json" --out "$SOURCE_DIR/regenerated-format-pilot.json"
cmp "$SOURCE_DIR/regenerated-format-pilot.json" "$PILOT/manifest.json"
(cd "$PILOT" && "$PYTHON_BIN" -m unittest -v test_pilot.py)
```

Run the following under a one-device guard on a permitted idle RTX A6000 with only that device visible and a 180-second case limit. Set `NEW_CASE_DIR` to a new output directory. The original runtime used source revision `484ebd8424e7a1fcff54f63a8ccb88b95f4ec4e9` with the train-only wrapper supplied here.

```bash
"$PYTHON_BIN" "$PILOT/run.py" --model-dir "$MODEL_DIR" --out "$NEW_CASE_DIR"
"$PYTHON_BIN" "$PILOT/verify.py" "$NEW_CASE_DIR"
```

The second command works on CPU. It regrades the new journal, verifies SQLite acceptance and rehashes the actual saved adapter and Adam tensors.

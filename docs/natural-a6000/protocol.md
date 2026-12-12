# Natural-length overlap experiment on two A6000s

The question is whether overlap improves training throughput when responses
terminate at different sampled lengths without injected stalls. This is a
separate experiment from the earlier sum study with artificial stragglers.

Freeze `configs/sum-natural-a6000.json` before launch and validate its SHA-256.
The prompt generator uses the existing few-shot sum family. The 20 training
and eight evaluation operand pairs are fresh, disjoint under commutation, and
exclude the prior sum study's prompts and the demonstration pairs. Reward is
the exact integer on the first nonempty line. The objective scores the entire
sampled trajectory. Both arms use full-vocabulary temperature-1 sampling with
the same 40-token cap on every job. Unequal realized lengths before the cap are
caused by EOS. The manifest has no synthetic delays or crash injections.

Use one learner device and one device shared by two rollout worker processes.
Hold the same two physical devices, runtime, model, policy, sample seeds,
arithmetic tasks and evaluation seeds within the full matched matrix.
Replay seed/arm order 53 sync/overlap, 67 overlap/sync, 79 sync/overlap.
Each arm uses five exact-policy Adam update barriers with four jobs per
barrier. The maximum is 800 accepted tokens per arm and 4,800 across six
arms. Worker loads and checkpoint commits remain inside the training clock.
The full clock also includes setup and evaluation. Learner sample wait is
host waiting and does not estimate GPU idle. Report observed capability,
memory, runtime fingerprint and coarse GPU telemetry.

Run the train-only dev probe once. Require a positive reward, nonzero finite
gradient, changed weights and cross-device behavior log-probability parity.
The dev outputs and time never enter the timed comparison. Admit all clean
pairs only after exact trajectory, final parameter, optimizer and held-out
output parity, zero policy lag and zero duplicate acceptance. Check every
recorded straggler delay is zero. Report rewards and actual optimizer steps,
including zero-reward windows if present.

Report each paired training and full-run rate, training and full wall time,
learner host wait, EOS/cap counts, the length histogram, and held-out quality.
For a consistent gain require all three training TPS ratios above 1 and at
least two observed accepted lengths and one EOS in each seed. Keep slow runs.
If natural variation is absent, the comparison has not tested it. If gains
are mixed, report the individual pairs. Elapsed times share a host and model.
This experiment measures the specified small workload, not production scale.

Take one window capped at 45 minutes on two permitted idle devices. Check
quota before launch and during the run. Stop below 25% weekly remaining,
on foreign CUDA allocations on the selected devices, or at the time cap.
Retain partial results. Run from a clean archive or worktree with
`PYTHON` set to the isolated pinned Torch 2.6.0+cu124 environment and its
cached pinned SmolLM2-135M-Instruct model. Use the existing GPU guard.

```sh
sha256sum -c docs/natural-a6000/manifest.sha256
timeout --foreground --signal=TERM 2700 python3 -m rollout_plane.gpu_guard \
  --gpus "$PERMITTED_GPUS" --telemetry "$RUN_ROOT-gpu.jsonl" -- \
  bash scripts/run_natural_a6000.sh "$RUN_ROOT"
```

# Cache capacity amendment

The first seed-149 attempt exited in static eager with a static-cache capacity error. Its guard stopped after about 29 seconds, and both launcher and guard exited. Device 0 returned to 2 MiB at 0% utilization with no compute contexts. No pair completed. The source run retained the failed case separately and excluded it from comparison.

The CPU preflight replayed the pinned tokenizer and chat template on all frozen inputs. The largest prefix has 194 tokens, and the static backend requires prefix plus cap minus one slots. With a cap of 192, the minimum is 385. Round up to a multiple of 128, giving 512 cache positions in both arms. The capacity is the only manifest field changed. No samples, rewards, prompts, token limits, seeds, arm order or quality thresholds changed. Seed 149 restarts from identical initialization and workload in both arms. The frozen original manifest, amended runtime manifest and preflight lengths are archived.

To reproduce the preflight, run `python cache_preflight.py manifest.json "$MODEL_DIR"` with the pinned dependencies and snapshot. This command loads only the tokenizer and configuration.

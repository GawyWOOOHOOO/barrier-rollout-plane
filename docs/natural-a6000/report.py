"""Validate the clean A6000 matrix and summarize the frozen natural-length comparison."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median


ARMS = ("sync", "overlap")
ZERO_FIELDS = ("duplicate_acceptances", "version_lag", "worker_restarts", "replayed_samples")
PAIR_FIELDS = (
    "source_sha256", "runtime_fingerprint", "device_allocation",
    "semantic_trajectories_sha256", "parameter_bytes_sha256", "optimizer_state_sha256",
    "initial_eval", "final_eval", "lengths", "stop_reasons", "behavior_logprob_max_abs_error",
)
CLOCK_FIELDS = (
    "run_wall_s_this_segment", "training_wall_s_this_segment",
    "model_load_s", "initial_eval_s_this_segment", "final_eval_s",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def histogram(samples):
    return {
        reason: dict(sorted(Counter(
            len(row["token_ids"]) for row in samples if row["stop_reason"] == reason
        ).items()))
        for reason in ("eos", "length")
    }


def summarize_run(matrix, manifest, seed, arm):
    name = f"{seed}-{arm}"
    result = read(matrix / name / "result.json")
    audit = read(matrix / f"{name}.audit.json")
    for record in (result, audit):
        require(
            (record["seed"], record["arm"], record["scenario"], record["backend"]) ==
            (seed, arm, "clean", "hf") and record["manifest_sha256"] == digest(manifest),
            f"{name} identity mismatch",
        )
    require(result["schema"] == 2 and result["resumed"] is False and
            result["segment_first_update"] == 0, f"{name} is not a fresh run")
    require(all(audit[field] == 0 for field in ZERO_FIELDS), f"{name} unclean audit")
    require(0 <= audit["behavior_logprob_max_abs_error"] <= manifest["behavior_logprob_atol"],
            f"{name} behavior log-prob drift")
    evaluation_ids = [task["task_id"] for task in manifest["taskset"]["evaluation"]]
    for field in ("initial_eval", "final_eval"):
        evaluation = result[field]
        rows = evaluation["rows"]
        require([row["task_id"] for row in rows] == evaluation_ids and
                evaluation["tasks"] == len(rows) and
                evaluation["reward"] == sum(row["reward"] for row in rows) / len(rows),
                f"{name} frozen evaluation mismatch")
    allocation = audit["device_allocation"]
    require(all(result["execution"][key] == value for key, value in allocation.items()),
            f"{name} allocation mismatch")
    require(all(audit[key] == result[key] for key in
                ("initial_eval", "final_eval", "source_sha256", "runtime_fingerprint", *CLOCK_FIELDS[:2])),
            f"{name} audit and result disagree")
    require(audit["parameter_bytes_sha256"] == result["final_parameter_bytes_sha256"],
            f"{name} checkpoint hash mismatch")
    for field in ("semantic_trajectories_sha256", "parameter_bytes_sha256", "optimizer_state_sha256"):
        require(len(audit[field]) == 64, f"{name} missing {field}")
    require(set(allocation) == {"learner_device", "rollout_devices"}, f"{name} missing devices")
    learner = allocation["learner_device"]
    workers = allocation["rollout_devices"]
    require(len(workers) == manifest["worker_count"] == 2 and workers[0] == workers[1] != learner,
            f"{name} expected dedicated learner and shared rollout GPU")
    devices = audit["runtime_fingerprint"]["cuda_devices"]
    require(all("A6000" in devices[device]["name"] for device in (learner, workers[0])) and
            devices[learner]["uuid_sha256"] != devices[workers[0]]["uuid_sha256"],
            f"{name} expected two distinct RTX A6000s")

    history = result["history"]
    width = manifest["samples_per_update"]
    cap = manifest["token_caps"][0]
    require([row["update"] for row in history] == list(range(manifest["updates"])),
            f"{name} update coverage")
    samples = []
    semantics = []
    overlap_host_s = 0.0
    for window in history:
        rows = window["samples"]
        require([row["ordinal"] for row in rows] == list(range(width)), f"{name} sample coverage")
        require(all(window[key] == 0 for key in
                    ("drops", "version_lag", "worker_faults_injected", "worker_restarts")),
                f"{name} unclean window")
        require(window["accepted_tokens"] == sum(len(row["token_ids"]) for row in rows),
                f"{name} window token total")
        require(window["consumed_sample_ids"] == [row["sample_id"] for row in rows],
                f"{name} consumed IDs mismatch")
        last_generation_end = max(row["generation_end_s"] for row in rows)
        for row in rows:
            require(row["straggler_delay_s"] == row["version_lag"] == 0 and
                    row["attempt"] == 1 and row["newly_accepted_this_segment"] is True,
                    f"{name} injected delay, retry, replay, or policy lag")
            require(row["policy_id"] == window["policy_id"], f"{name} sample policy mismatch")
            ordinal = row["ordinal"]
            index = window["update"] * width + ordinal
            task = manifest["taskset"]["train"][index % len(manifest["taskset"]["train"])]
            request = {"task_id": task["task_id"], "prompt": task["prompt"],
                       "ordinal": ordinal, "max_new_tokens": cap, "seed": seed * 100000 + index}
            require(row["task_id"] == task["task_id"], f"{name} training task mismatch")
            semantics.append({
                "sample_key": f"{window['update']:08d}:{ordinal:08d}", "policy_id": row["policy_id"],
                "request": request, **{key: row[key] for key in
                    ("token_ids", "behavior_logprobs", "text", "stop_reason",
                     "prediction", "valid_format", "reward")},
            })
            length = len(row["token_ids"])
            reason = row["stop_reason"]
            require(row["max_new_tokens"] == cap and 0 < length <= cap and
                    reason in ("eos", "length") and (reason != "length" or length == cap),
                    f"{name} cap/stop mismatch")
            require(result["segment_id"] == window["segment_id"] ==
                    row["backward_segment_id"] == row["generation_segment_id"],
                    f"{name} inconsistent offset clock")
            start, end = row["backward_start_s"], row["backward_end_s"]
            require(0 <= row["generation_start_s"] <= row["generation_end_s"] <= start <= end
                    <= result["run_wall_s_this_segment"], f"{name} invalid offset order")
            overlap_host_s += max(0.0, min(end, last_generation_end) - start)
        samples.extend(rows)
    require(arm != "sync" or overlap_host_s == 0, f"{name} sync barrier violated")
    count = len(samples)
    lengths = [len(row["token_ids"]) for row in samples]
    stops = dict(Counter(row["stop_reason"] for row in samples))
    tokens = sum(lengths)
    require(count == len({row["sample_id"] for row in samples}) ==
            result["durable_accepted_samples"] == audit["accepted_samples"],
            f"{name} acceptance count mismatch")
    require(tokens == audit["accepted_tokens"] == result["accepted_tokens"] and
            lengths == audit["lengths"] and stops == audit["stop_reasons"],
            f"{name} sample evidence mismatch")

    require(digest(semantics) == audit["semantic_trajectories_sha256"],
            f"{name} sample trajectory digest differs from audit")
    require(max(row["behavior_logprob_max_abs_error"] for row in samples) ==
            audit["behavior_logprob_max_abs_error"], f"{name} behavior audit mismatch")

    clocks = {key: result[key] for key in CLOCK_FIELDS}
    require(all(math.isfinite(value) and value > 0 for value in clocks.values()),
            f"{name} invalid clocks")
    training = clocks["training_wall_s_this_segment"]
    full = clocks["run_wall_s_this_segment"]
    require(training + sum(clocks[key] for key in CLOCK_FIELDS[2:]) <= full,
            f"{name} inconsistent timing boundaries")
    wait = sum(row["learner_sample_wait_s"] for row in history)
    require(0 <= wait <= training and math.isclose(tokens / training,
            result["accepted_tokens_per_training_s_this_segment"], rel_tol=1e-9),
            f"{name} inconsistent wait/TPS")
    return {
        "result_path": f"{name}/result.json",
        "audit_path": f"{name}.audit.json",
        "audit": audit,
        "clocks_s": clocks,
        "barrier_parameter_hashes": [row["parameter_bytes_sha256"] for row in history],
        "window_s": [row["window_s"] for row in history],
        "window_learner_sample_wait_s": [row["learner_sample_wait_s"] for row in history],
        "accepted_training_tps": tokens / training,
        "accepted_full_run_tps": tokens / full,
        "learner_sample_wait_s": wait,
        "learner_sample_wait_fraction_of_training": wait / training,
        "backward_before_last_generation_end_host_s": overlap_host_s,
        "length_histogram_by_stop": histogram(samples),
    }


def summarize(matrix, manifest):
    seeds = manifest["seeds"]
    width = manifest["samples_per_update"]
    caps = manifest["token_caps"]
    require(manifest["schema"] == 2 and len(seeds) == len(set(seeds)) == 3 and
            manifest["updates"] == 5 and width == 4 and caps == [40] * width,
            "expected the frozen three-seed, five-update, four-sample cap-40 design")
    require(manifest["stragglers"] == [] and set(manifest["scenarios"]) == {"clean"},
            "expected clean-only manifest with no stragglers")
    expected = {f"{seed}-{arm}" for seed in seeds for arm in ARMS}
    require({p.parent.name for p in matrix.glob("*/result.json")} == expected,
            "completed matrix does not match frozen cases")
    pairs = []
    shared_runtime = None
    for seed in seeds:
        sync, overlap = (summarize_run(matrix, manifest, seed, arm) for arm in ARMS)
        left, right = sync["audit"], overlap["audit"]
        runtime = tuple(left[key] for key in ("source_sha256", "runtime_fingerprint", "device_allocation"))
        if shared_runtime is None:
            shared_runtime = runtime
        require(runtime == shared_runtime, f"seed {seed} used different source, runtime or devices")
        for field in PAIR_FIELDS:
            require(left[field] == right[field], f"seed {seed} pairing differs in {field}")
        require(sync["barrier_parameter_hashes"] == overlap["barrier_parameter_hashes"],
                f"seed {seed} per-barrier weights differ")
        comparison_path = f"{seed}-sync-vs-{seed}-overlap.audit.json"
        comparison = read(matrix / comparison_path)
        require({key: value for key, value in comparison.items() if key != "comparison"} == left,
                f"seed {seed} pair audit does not match sync audit")
        verdict = comparison["comparison"]
        require(all(verdict[field] is True for field in
                    ("exact_semantic_trajectories", "exact_parameters", "exact_optimizer", "exact_evaluation"))
                and verdict["version_lag"] == verdict["duplicate_acceptances"] == 0,
                f"seed {seed} exact comparison failed")
        distinct = len(set(left["lengths"]))
        eos = left["stop_reasons"].get("eos", 0)
        pairs.append({
            "seed": seed, "sync": sync, "overlap": overlap,
            "pair_audit_path": comparison_path, "pair_audit": verdict,
            "distinct_lengths": distinct, "eos_count": eos,
            "length_gate_passed": distinct >= 2 and eos >= 1,
            "training_tps_ratio_overlap_over_sync": overlap["accepted_training_tps"] / sync["accepted_training_tps"],
            "full_run_tps_ratio_overlap_over_sync": overlap["accepted_full_run_tps"] / sync["accepted_full_run_tps"],
        })
    ratios = [pair["training_tps_ratio_overlap_over_sync"] for pair in pairs]
    full_ratios = [pair["full_run_tps_ratio_overlap_over_sync"] for pair in pairs]
    return {
        "manifest_sha256": digest(manifest), "manifest": manifest, "pairs": pairs,
        "all_length_gates_passed": all(pair["length_gate_passed"] for pair in pairs),
        "training_tps_wins": sum(ratio > 1 for ratio in ratios),
        "full_run_tps_wins": sum(ratio > 1 for ratio in full_ratios),
        "median_training_tps_ratio": median(ratios),
        "median_full_run_tps_ratio": median(full_ratios),
        "gain_criterion_met": all(pair["length_gate_passed"] for pair in pairs) and all(
            ratio > 1 for ratio in ratios
        ),
    }


def markdown(metrics):
    pairs = metrics["pairs"]
    wins = metrics["training_tps_wins"]
    full_wins = metrics["full_run_tps_wins"]
    if metrics["gain_criterion_met"]:
        outcome = "All three seed pairs met the natural-length gate and favored overlap on training TPS."
    elif not metrics["all_length_gates_passed"]:
        outcome = "The natural-length gate failed for at least one seed pair, so the planned gain criterion was not met."
    elif wins == 0:
        outcome = "Overlap did not improve training TPS in any matched seed pair."
    else:
        outcome = "Training TPS results were mixed across matched seed pairs, so the planned gain criterion was not met."

    lines = [
        "# Natural-length rollout overlap on two RTX A6000s", "", outcome, "",
        f"Training TPS improved in {wins}/{len(pairs)} pairs "
        f"(median overlap/sync {metrics['median_training_tps_ratio']:.3f}×). "
        f"Full-run TPS improved in {full_wins}/{len(pairs)} pairs "
        f"(median {metrics['median_full_run_tps_ratio']:.3f}×). "
        "These are descriptive ratios from three paired runs.", "",
        "Both arms used the same cap of 40 and accepted 20 samples per run across five exact-policy "
        "optimizer barriers. All recorded sample delays, version lags, drops and duplicate acceptances "
        "were zero. Each pair matched trajectory and behavior evidence, per-barrier and final "
        "weights, final optimizer state, and initial and final evaluation rows exactly.", "",
        "| Seed | Arm | Accepted tokens | Train s | Full s | Train tok/s | Full tok/s | Host sample wait s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pair in pairs:
        for arm in ARMS:
            run = pair[arm]
            clock = run["clocks_s"]
            lines.append(
                f"| {pair['seed']} | {arm} | {run['audit']['accepted_tokens']} | "
                f"{clock['training_wall_s_this_segment']:.3f} | {clock['run_wall_s_this_segment']:.3f} | "
                f"{run['accepted_training_tps']:.3f} | {run['accepted_full_run_tps']:.3f} | "
                f"{run['learner_sample_wait_s']:.3f} |"
            )
    lines += [
        "", "| Seed | Train TPS ratio | Full TPS ratio | Distinct lengths | EOS / cap stops | Length gate | Eval reward initial → final |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for pair in pairs:
        audit = pair["sync"]["audit"]
        stops = audit["stop_reasons"]
        lines.append(
            f"| {pair['seed']} | {pair['training_tps_ratio_overlap_over_sync']:.3f}× | "
            f"{pair['full_run_tps_ratio_overlap_over_sync']:.3f}× | {pair['distinct_lengths']} | "
            f"{stops.get('eos', 0)} / {stops.get('length', 0)} | "
            f"{'pass' if pair['length_gate_passed'] else 'fail'} | "
            f"{audit['initial_eval']['reward']:.3f} → {audit['final_eval']['reward']:.3f} |"
        )
    lines += ["", "Accepted token-length counts by stop reason (one entry per pair)", ""]
    for pair in pairs:
        counts = pair["sync"]["length_histogram_by_stop"]
        distribution = []
        for reason, label in (("eos", "EOS"), ("length", "cap")):
            values = ", ".join(f"{length}×{count}" for length, count in counts[reason].items())
            distribution.append(f"{label} {values or 'none'}")
        lines.append(f"- Seed {pair['seed']} — " + ", ".join(distribution))
    lines += [
        "", "| Seed | Arm | Learner model load s | Initial eval s | Final eval s | Backward before final generation end s |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for pair in pairs:
        for arm in ARMS:
            run = pair[arm]
            clock = run["clocks_s"]
            lines.append(
                f"| {pair['seed']} | {arm} | {clock['model_load_s']:.3f} | "
                f"{clock['initial_eval_s_this_segment']:.3f} | {clock['final_eval_s']:.3f} | "
                f"{run['backward_before_last_generation_end_host_s']:.3f} |"
            )
    lines += [
        "", "Training wall starts after initial evaluation and checkpoint creation. It includes worker "
        "spawn and model loads, rollout, backward, optimizer steps, checkpoint writes and worker teardown. "
        "Full wall is timed inside the trainer invocation through final evaluation, before result JSON write. "
        "Both TPS measures use accepted training completion tokens, including sampled EOS.", "",
        "Sample wait measures time the learner host spent waiting for staged samples. The backward column clips each "
        "host backward interval at the last generation completion in its window. These intervals characterize "
        "runtime scheduling. GPU utilization requires device telemetry.", "",
        "The frozen evaluation checks paired behavior on a small arithmetic task. The clean comparison "
        "does not exercise crash recovery. Exact results and audit evidence are in [metrics.json](metrics.json).",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        metrics = summarize(args.matrix, read(args.manifest))
        report = markdown(metrics)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Report verification failed: {error}\n")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    (args.output / "findings.md").write_text(report)


if __name__ == "__main__":
    main()

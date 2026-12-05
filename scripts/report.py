"""Validate a complete matched matrix and export compact, sanitized evidence.

Uses only the standard library. Refuses partial matrices and resumed performance
runs. Input file hashes identify evidence without exporting source host paths.
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys

# Direct `python /path/to/scripts/report.py` launches must resolve the exact
# repository metric implementation independently of the caller's working dir.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rollout_plane.scheduling import RequestTrace, summarize_traces


SEEDS = (17, 29, 43)
ARMS = ("sync", "overlap")
POLICIES = ("fifo", "length_aging")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True).encode()


def finite(value):
    if isinstance(value, float):
        check(math.isfinite(value), "nonfinite metric")
    elif isinstance(value, dict):
        for child in value.values():
            finite(child)
    elif isinstance(value, list):
        for child in value:
            finite(child)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)


def metrics_equal(stored, computed):
    """Compare every nested metric, with tolerance for numeric roundoff only."""
    if isinstance(computed, dict):
        return (isinstance(stored, dict) and stored.keys() == computed.keys()
                and all(metrics_equal(stored[key], value) for key, value in computed.items()))
    if isinstance(computed, list):
        return (isinstance(stored, list) and len(stored) == len(computed)
                and all(metrics_equal(a, b) for a, b in zip(stored, computed)))
    if isinstance(computed, (int, float)) and not isinstance(computed, bool):
        return isinstance(stored, (int, float)) and not isinstance(stored, bool) and close(stored, computed)
    return stored == computed


def device_signature(observations):
    return [(device["index"], device["name"]) for device in observations["devices"]]


def read(path, hashes, label):
    check(path.is_file(), f"incomplete matrix: missing {label}")
    raw = path.read_bytes()
    hashes[label] = digest(raw)
    value = json.loads(raw)
    finite(value)
    return value


def telemetry(path, hashes, label):
    check(path.is_file(), f"incomplete matrix: missing {label}")
    raw = path.read_bytes()
    hashes[label] = digest(raw)
    rows = [json.loads(line) for line in raw.splitlines() if line]
    check(len(rows) >= 2, "telemetry needs initial and final observations")
    finite(rows)
    ids = {d["index"] for d in rows[0]["devices"]}
    check(ids, "empty device telemetry")
    check(all({d["index"] for d in row["devices"]} == ids for row in rows), "device telemetry changed")
    check(all(b["offset_s"] >= a["offset_s"] for a, b in zip(rows, rows[1:])), "telemetry time reversal")
    devices = []
    for index in sorted(ids):
        values = [next(d for d in row["devices"] if d["index"] == index) for row in rows]
        names = {d["name"] for d in values}
        check(len(names) == 1, "GPU identity changed")
        check(all(0 <= d["utilization_pct"] <= 100 and d["memory_mib"] >= 0 for d in values), "invalid telemetry")
        devices.append({"index": index, "name": values[0]["name"], "observations": len(values),
                        "sampled_zero_utilization_fraction": sum(d["utilization_pct"] == 0 for d in values) / len(values),
                        "mean_sampled_utilization_pct": sum(d["utilization_pct"] for d in values) / len(values),
                        "peak_sampled_memory_mib": max(d["memory_mib"] for d in values)})
    return {"scope": "whole process including load/evaluation; nominal 500 ms sleep plus query overhead; actual offsets retained; not a learner idle counter",
            "elapsed_s": rows[-1]["offset_s"] - rows[0]["offset_s"], "devices": devices}


def training_samples(path, result, cfg, hashes, label):
    check(path.is_file(), f"incomplete matrix: missing {label}")
    # Hash the closed database before opening read-only. The caller must copy
    # SQLite together with any WAL/SHM sidecars only after the run has exited.
    hashes[label] = digest(path.read_bytes())
    db = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        rows = list(db.execute("SELECT sample_id,run_id,policy_id,sample_key,request,state,attempt,payload FROM samples ORDER BY seq"))
        events = list(db.execute("SELECT sample_id,kind FROM events WHERE kind='accepted'"))
    finally:
        db.close()
    expected = cfg["updates"] * cfg["samples_per_update"]
    check(len(rows) == expected, "durable sample count mismatch")
    check(len(events) == expected and len({r["sample_id"] for r in events}) == expected, "duplicate/missing acceptance")
    by_id = {}
    evidence = []
    for row in rows:
        check(row["state"] == "accepted" and row["run_id"] == result["run_id"], "unaccepted or wrong-run evidence")
        req, payload = json.loads(row["request"]), json.loads(row["payload"])
        finite(payload)
        check(len(payload["token_ids"]) == req["length"], "sample token budget mismatch")
        check(len(payload["behavior_logprobs"]) == len(payload["token_ids"]), "sample probability evidence mismatch")
        check(all(isinstance(t, int) and t >= 0 for t in payload["token_ids"]), "invalid token IDs")
        check(all(p <= 0 for p in payload["behavior_logprobs"]), "invalid behavior log probabilities")
        check(payload["prompt"] == req["prompt"] and payload["seed"] == req["seed"], "sample request/evidence mismatch")
        item = {key: row[key] for key in ("sample_id", "policy_id", "sample_key", "state", "attempt")}
        item.update(request=req, token_ids=payload["token_ids"], behavior_logprobs=payload["behavior_logprobs"],
                    generation_s=payload["generation_end"] - payload["generation_start"])
        check(item["generation_s"] >= 0, "generation time reversal")
        by_id[row["sample_id"]] = item
        evidence.append(item)
    for row in result["history"]:
        ids = row["consumed_sample_ids"]
        check(len(ids) == cfg["samples_per_update"] and len(set(ids)) == len(ids), "consumed ID count mismatch")
        for index, sample_id in enumerate(ids):
            item = by_id.get(sample_id)
            check(item is not None and item["policy_id"] == row["policy_id"], "consumed policy mismatch")
            check(item["sample_key"] == f"{row['update']}:{index}", "consumption order mismatch")
    return evidence


def validate_training(root, hashes):
    runs, samples, common = [], {}, None
    for seed in SEEDS:
        for arm in ARMS:
            name = f"train-{seed}-{arm}"
            manifest = read(root / name / "manifest.json", hashes, name + "/manifest.json")
            result = read(root / name / "result.json", hashes, name + "/result.json")
            value = manifest["manifest"]
            check(value["seed"] == seed and value["arm"] == arm, "training seed/arm mismatch")
            check(digest(canonical(value)) == manifest["manifest_sha256"] == result["manifest_sha256"], "manifest hash mismatch")
            check(result["run_id"] == manifest["run_id"], "run identity mismatch")
            check(not result["resumed"] and result["segment_start_update"] == 0, "resumed run excluded from comparison")
            comparable = {k: v for k, v in value.items() if k not in ("seed", "arm")}
            if common is None:
                common = comparable
            check(comparable == common, "training manifests/devices differ")
            cfg = value["config"]
            check(cfg["seeds"] == list(SEEDS) and cfg["arms"] == list(ARMS), "declared comparison matrix mismatch")
            history = result["history"]
            check(len(history) == cfg["updates"], "incomplete update history")
            per_update_tokens = sum(cfg["long_tokens"] if i % cfg["long_every"] == 0 else cfg["short_tokens"]
                                    for i in range(cfg["samples_per_update"]))
            for update, row in enumerate(history):
                check(row["update"] == update and row["accepted_tokens"] == per_update_tokens, "update/token count mismatch")
                check(row["policy_id"].startswith(str(update) + ":"), "policy generation mismatch")
                if update:
                    check(row["policy_id"].split(":", 1)[1] == history[update-1]["next_policy_id"], "policy chain mismatch")
                check(row["version_lag"] == 0 and row["drops"] == 0, "strict on-policy contract violated")
                check(0 <= row["behavior_logprob_max_abs_error"] <= cfg["behavior_logprob_atol"], "probability parity gate violated")
                check(row["compute_window_s"] > 0 and 0 <= row["learner_sample_wait_s"] <= row["compute_window_s"], "invalid sample wait")
                check(0 <= row["backward_s"] <= row["compute_window_s"], "invalid backward time")
                check(close(row["compute_window_tokens_per_s"], per_update_tokens / row["compute_window_s"]), "compute throughput mismatch")
            check(history[-1]["next_policy_id"] == result["final_policy_id"], "final policy chain mismatch")
            tokens = per_update_tokens * cfg["updates"]
            compute = sum(r["compute_window_s"] for r in history)
            wait = sum(r["learner_sample_wait_s"] for r in history)
            check(result["training_wall_s"] >= compute > 0 and result["run_wall_s"] >= result["training_wall_s"], "wall time mismatch")
            check(close(result["accepted_tokens_per_training_s"], tokens / result["training_wall_s"]), "training throughput mismatch")
            for evaluation in (result["initial_eval"], result["final_eval"]):
                check(0 <= evaluation["sampled_reward"] <= 1 and 0 <= evaluation["greedy_reward"] <= 1, "invalid evaluation reward")
                check(evaluation["prompts"] == len(cfg["evaluation_digits"]) * len(cfg["evaluation_tasks"]) * len(cfg["evaluation_lengths"]), "evaluation denominator mismatch")
            samples[name] = training_samples(root / name / "rollouts.sqlite", result, cfg, hashes, name + "/rollouts.sqlite")
            runtime_keys = ("python", "torch", "cuda", "device", "threads_per_process", "backend", "trainable_parameters", "parameters")
            runtime = {k: result["runtime"][k] for k in runtime_keys}
            runs.append({"name": name, "seed": seed, "arm": arm, "run_id": result["run_id"],
                         "manifest_sha256": result["manifest_sha256"], "runtime": runtime,
                         "initial_eval": result["initial_eval"], "final_eval": result["final_eval"],
                         "final_policy_id": result["final_policy_id"], "accepted_tokens": tokens,
                         "training_wall_s": result["training_wall_s"], "run_wall_s": result["run_wall_s"],
                         "accepted_tokens_per_training_s": tokens / result["training_wall_s"],
                         "compute_window_s": compute, "sample_wait_s": wait, "sample_wait_fraction_of_compute_window": wait / compute,
                         "backward_s": sum(r["backward_s"] for r in history), "history": history,
                         "telemetry": telemetry(root / (name + "-gpu.jsonl"), hashes, name + "-gpu.jsonl")})
    first = runs[0]
    check(all(device_signature(row["telemetry"]) == device_signature(first["telemetry"]) for row in runs),
          "training physical GPUs differ across matrix")
    check(all(row["runtime"] == first["runtime"] for row in runs), "training runtime/backend differs across matrix")
    pairs = []
    for seed in SEEDS:
        a, b = [next(r for r in runs if r["seed"] == seed and r["arm"] == arm) for arm in ARMS]
        check(a["runtime"] == b["runtime"], "paired training runtime mismatch")
        check(a["initial_eval"] == b["initial_eval"], "paired initial evaluation mismatch")
        check([(d["index"], d["name"]) for d in a["telemetry"]["devices"]] ==
              [(d["index"], d["name"]) for d in b["telemetry"]["devices"]], "paired physical GPU mismatch")
        def sample_signature(name):
            return [{k: v for k, v in s.items() if k in ("sample_key", "request", "token_ids", "behavior_logprobs")}
                    for s in samples[name]]
        pairs.append({"seed": seed, "final_policy_equal": a["final_policy_id"] == b["final_policy_id"],
                      "final_evaluation_equal": a["final_eval"] == b["final_eval"],
                      "rollout_evidence_equal": sample_signature(a["name"]) == sample_signature(b["name"]),
                      "overlap_to_sync_throughput_ratio": b["accepted_tokens_per_training_s"] / a["accepted_tokens_per_training_s"],
                      "overlap_minus_sync_sample_wait_s": b["sample_wait_s"] - a["sample_wait_s"]})
    aggregate = {}
    for arm in ARMS:
        rows = [r for r in runs if r["arm"] == arm]
        total_tokens = sum(r["accepted_tokens"] for r in rows)
        seconds = sum(r["training_wall_s"] for r in rows)
        aggregate[arm] = {"accepted_tokens": total_tokens, "training_wall_s": seconds,
                          "accepted_tokens_per_training_s": total_tokens / seconds,
                          "sample_wait_fraction_of_compute_window": sum(r["sample_wait_s"] for r in rows) / sum(r["compute_window_s"] for r in rows),
                          "mean_initial_sampled_reward": sum(r["initial_eval"]["sampled_reward"] for r in rows) / len(rows),
                          "mean_final_sampled_reward": sum(r["final_eval"]["sampled_reward"] for r in rows) / len(rows),
                          "mean_final_greedy_reward": sum(r["final_eval"]["greedy_reward"] for r in rows) / len(rows)}
    return {"manifest": common, "runs": runs, "pairs": pairs, "aggregate": aggregate}, samples


def validate_serving(root, hashes):
    runs, common = [], None
    for repeat in range(3):
        for policy in POLICIES:
            name = f"serve-{repeat}-{policy}"
            manifest = read(root / name / "manifest.json", hashes, name + "/manifest.json")
            result = read(root / name / "result.json", hashes, name + "/result.json")
            check(result["policy"] == policy, "serving policy mismatch")
            check(manifest["manifest_sha256"] == result["manifest_sha256"], "serving manifest hash mismatch")
            if common is None:
                common = manifest
            check(manifest == common, "serving manifests differ")
            check(result["initial_policy_sha256"] == result["final_policy_sha256"], "serving weights changed")
            ids = {r["request_id"] for r in manifest["resolved_requests"]}
            traces, samples = result["traces"], result["samples"]
            check(len(traces) == len(ids) == len(samples), "serving request count mismatch")
            check({t["request_id"] for t in traces} == {s["request_id"] for s in samples} == ids, "serving request identity mismatch")
            metrics = result["metrics"]
            recomputed = summarize_traces([RequestTrace(**trace) for trace in traces])
            check(metrics_equal(metrics, recomputed), "serving metrics differ from recomputed traces")
            check(metrics["requests"] == len(ids), "serving metric denominator mismatch")
            check(metrics["accepted_tokens"] == sum(t["accepted_tokens"] for t in traces), "serving accepted token mismatch")
            check(metrics["output_tokens"] == sum(t["output_tokens"] for t in traces), "serving output token mismatch")
            check(metrics["failures"] == sum(t["error"] is not None for t in traces), "serving failure count mismatch")
            check(metrics["elapsed_s"] > 0 and close(metrics["accepted_tokens_per_s"], metrics["accepted_tokens"] / metrics["elapsed_s"]), "serving throughput mismatch")
            by_id = {r["request_id"]: r for r in manifest["resolved_requests"]}
            sample_by_id = {s["request_id"]: s for s in samples}
            for trace in traces:
                request, sample = by_id[trace["request_id"]], sample_by_id[trace["request_id"]]
                check(trace["request_class"] == request.get("class", request.get("request_class")), "serving request class mismatch")
                check(trace["output_tokens"] == len(sample["token_ids"]) == len(sample["behavior_logprobs"]), "serving probability evidence mismatch")
                check(sample["prompt"] == request["prompt"] and sample["sample_seed"] == request["sample_seed"], "serving sample identity mismatch")
                if trace["error"] is None:
                    check(trace["output_tokens"] == request["output_budget"] == trace["accepted_tokens"], "serving output budget mismatch")
                check(0 <= trace["enqueued_at"] <= trace["dispatched_at"] <= trace["completed_at"], "serving time reversal")
                if trace["first_token_at"] is not None:
                    check(trace["dispatched_at"] <= trace["first_token_at"] <= trace["completed_at"], "invalid first token time")
            row = {k: result[k] for k in ("backend", "policy", "manifest_sha256", "initial_policy_sha256", "runtime", "measurement", "metrics", "traces", "samples")}
            row.update(name=name, repeat=repeat, telemetry=telemetry(root / (name + "-gpu.jsonl"), hashes, name + "-gpu.jsonl"))
            runs.append(row)
    first = runs[0]
    check(all(device_signature(row["telemetry"]) == device_signature(first["telemetry"]) for row in runs),
          "serving physical GPU differs across matrix")
    check(all(row["runtime"] == first["runtime"] and row["backend"] == first["backend"]
              and row["initial_policy_sha256"] == first["initial_policy_sha256"] for row in runs),
          "serving runtime/backend/weights differ across matrix")
    pairs = []
    for repeat in range(3):
        a, b = [next(r for r in runs if r["repeat"] == repeat and r["policy"] == policy) for policy in POLICIES]
        check(a["runtime"] == b["runtime"] and a["initial_policy_sha256"] == b["initial_policy_sha256"], "serving runtime/weight mismatch")
        def signature(row):
            return sorted(({k: v for k, v in s.items() if k != "token_timestamps"} for s in row["samples"]), key=lambda s: s["request_id"])
        check(signature(a) == signature(b), "serving tokens/probabilities differ across dispatch policies")
        pairs.append({"repeat": repeat, "sample_evidence_equal": True,
                      "length_to_fifo_throughput_ratio": b["metrics"]["accepted_tokens_per_s"] / a["metrics"]["accepted_tokens_per_s"],
                      "length_minus_fifo_ttft_p95_s": b["metrics"]["ttft_p95_s"] - a["metrics"]["ttft_p95_s"],
                      "length_minus_fifo_latency_p95_s": b["metrics"]["latency_p95_s"] - a["metrics"]["latency_p95_s"]})
    return {"manifest": common, "runs": runs, "pairs": pairs}


def markdown(data):
    training, serving = data["training"], data["serving"]
    lines = ["# Measured comparison", "", "All rows below come from the validated complete matrix. Three seeds/repeats are descriptive evidence, not a statistical significance claim.", "", "## Training", "", "| Arm | Accepted tokens | Training wall (s) | Tokens/s | Host sample wait / compute window | Initial sampled reward | Final sampled reward |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, row in training["aggregate"].items():
        lines.append(f"| {arm} | {row['accepted_tokens']} | {row['training_wall_s']:.3f} | {row['accepted_tokens_per_training_s']:.3f} | {row['sample_wait_fraction_of_compute_window']:.3%} | {row['mean_initial_sampled_reward']:.4f} | {row['mean_final_sampled_reward']:.4f} |")
    lines.extend(["", "Training wall includes per-update worker creation, checkpoint loading, hashing and checkpoint writes. Initial/final evaluation is excluded from training wall and included in run wall. Compute-window timing excludes final hash/checkpoint writes. Host sample waiting includes startup and is not measured GPU idle time.", "", "| Seed | Overlap / sync throughput | Final weights equal | Evaluation equal | Rollout evidence equal |", "| --- | ---: | --- | --- | --- |"])
    for row in training["pairs"]:
        lines.append(f"| {row['seed']} | {row['overlap_to_sync_throughput_ratio']:.4f} | {row['final_policy_equal']} | {row['final_evaluation_equal']} | {row['rollout_evidence_equal']} |")
    lines.extend(["", "## Serving", "", "Same frozen offered requests and per-request seeds; only dispatch policy changes. Loading and one fixed warmup are outside the measured interval. The predictor uses declared classes and output budgets. These exact-budget constrained tasks do not test natural-language output-length prediction.", "", "| Repeat | Policy | Tokens/s | p95 TTFT (s) | p95 completion latency (s) | Failures |", "| --- | --- | ---: | ---: | ---: | ---: |"])
    for row in serving["runs"]:
        m = row["metrics"]
        lines.append(f"| {row['repeat']} | {row['policy']} | {m['accepted_tokens_per_s']:.3f} | {m['ttft_p95_s']:.4f} | {m['latency_p95_s']:.4f} | {m['failures']} |")
    lines.extend(["", "Individual traces, cohorts, every update and per-run runtime are retained in results.json. Training token/probability evidence is in training-samples.json.gz. All source evidence files are SHA-256 identified without exporting source host paths.", "", "Telemetry uses a nominal 500 ms sleep plus query overhead across loading, evaluation and training; raw offsets retain the actual cadence. Sampled zero-utilization fraction is a coarse device observation, not continuous utilization or learner idle time; short gaps can be missed. The advisory GPU lock does not reserve hardware against unrelated lab users.", "", "The backend uses eager Transformers with full-prefix recomputation and a process per training update. It does not establish optimized vLLM/SGLang throughput, continuous batching, multi-node scale, or general reasoning improvements. The SQLite lease tests cover retained local disk and process death, not host/disk loss.", ""])
    return "\n".join(lines)


def build(root, output):
    root, output = Path(root), Path(output)
    check(not output.exists(), "output exists; choose a fresh directory")
    hashes = {}
    training, samples = validate_training(root, hashes)
    serving = validate_serving(root, hashes)
    check(training["runs"][0]["runtime"]["backend"] == serving["runs"][0]["backend"],
          "training/serving model backend differs")
    data = {"schema": 1, "training": training, "serving": serving, "input_sha256": hashes}
    # Reject unexpected private host locations rather than attempting redaction.
    serialized = json.dumps(data, sort_keys=True, indent=2)
    check(not any(marker in serialized for marker in ("/Users/", "/home/", "/tmp/", "gpu_uuid", "hostname")), "private host metadata in export")
    output.mkdir(parents=True)
    (output / "results.json").write_text(serialized + "\n")
    compressed = gzip.compress(canonical(samples), mtime=0)
    (output / "training-samples.json.gz").write_bytes(compressed)
    data["training_samples_sha256"] = digest(compressed)
    (output / "results.json").write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    (output / "report.md").write_text(markdown(data))
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    build(args.results, args.output)


if __name__ == "__main__":
    main()

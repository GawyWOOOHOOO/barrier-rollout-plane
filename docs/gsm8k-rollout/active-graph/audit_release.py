"""Regrade and audit the published active-update records without a model or GPU."""
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from verify import audit_case, digest, require, token_count
from grader import evaluate


def aligned(left, right):
    token_matches = 0
    exact_logprobs = 0
    max_gap = None
    for a, b in zip(left, right, strict=True):
        if any(a[k] != b[k] for k in ("token_ids", "stop_reason", "text")):
            continue
        token_matches += 1
        exact_logprobs += a["behavior_logprobs"] == b["behavior_logprobs"]
        gap = max(abs(x - y) for x, y in zip(a["behavior_logprobs"], b["behavior_logprobs"], strict=True))
        max_gap = gap if max_gap is None else max(max_gap, gap)
    return {"samples": len(left), "token_stop_text_matches": token_matches,
            "exact_logprob_vectors": exact_logprobs, "max_abs_logprob_gap_on_matches": max_gap}


def check_scores(samples, tasks, manifest):
    for sample, task in zip(samples, tasks, strict=True):
        require(sample["task_id"] == task["task_id"] and
                all(sample[k] == v for k, v in evaluate(task, sample["text"]).items()),
                "task identity or grader mismatch")
        token_count(sample, manifest["cap"])


def audit_case_records(case, manifest, key, receipt):
    require(case["manifest_sha256"] == digest(manifest)
            and case["model_revision"] == manifest["model_revision"], "wrong case provenance")
    state_receipt = {k: v for k, v in receipt.items() if k != "adam_second_moment_nonzero"}
    metrics = audit_case(case, manifest, key, state_receipt)
    width = manifest["width"]
    effective = []
    prev = case["initial_adapter_sha256"]
    rewards = []
    for i, w in enumerate(case["history"]):
        samples = w["samples"]
        check_scores(samples, manifest["train"][width * i:width * (i + 1)], manifest)
        reward = sum(s["reward"] for s in samples)
        rewards.append({"correct": int(reward), "parseable": sum(s["valid_format"] for s in samples),
                        "grad_norm": w["grad_norm"], "adapter_changed": prev != w["next_adapter_sha256"]})
        if i >= manifest["warmup"] and reward > 0 and w["grad_norm"] > 0 and prev != w["next_adapter_sha256"]:
            effective.append(i)
        prev = w["next_adapter_sha256"]
    evaluation = case["evaluation"]
    check_scores(evaluation, manifest["eval"], manifest)
    return {**metrics, "windows": rewards, "effective_timed_steps": effective,
            "nonzero_second_moment": receipt["adam_second_moment_nonzero"],
            "heldout": {"correct": int(sum(s["reward"] for s in evaluation)),
                        "parseable": sum(s["valid_format"] for s in evaluation), "total": len(evaluation)},
            "warmup_s": case["warmup_s"], "eval_s": case["evaluation_s"],
            "capture_warmup_s": case["setup"][0]["warmup_seconds"] if case["setup"] else None}


def audit_pair(static, graph, static_metrics, graph_metrics, static_receipt, graph_receipt):
    paired = list(zip(static["history"], graph["history"], strict=True))
    exact_training = all(a["samples"] == b["samples"] and a["grad_norm"] == b["grad_norm"] for a, b in paired)
    state_fields = ("policy_id", "next_adapter_sha256", "optimizer_sha256")
    state_matches = sum(all(a[k] == b[k] for k in state_fields) for a, b in paired)
    exact_state = (static["initial_adapter_sha256"] == graph["initial_adapter_sha256"]
                   and state_matches == len(paired) and static_receipt == graph_receipt)
    exact_eval = static["evaluation"] == graph["evaluation"]
    active = all(bool(m["effective_timed_steps"] and m["nonzero_second_moment"])
                 for m in (static_metrics, graph_metrics))
    steady = graph_metrics["steady_tokens_per_s"] / static_metrics["steady_tokens_per_s"]
    full = static_metrics["full_s"] / graph_metrics["full_s"]
    streams = [[s for w in case["history"] for s in w["samples"]] for case in (static, graph)]
    return {"exact_training_records": exact_training, "exact_state": exact_state,
            "exact_evaluation_records": exact_eval, "state_barrier_matches": state_matches,
            "effective_update_gate": active, "training": aligned(*streams),
            "eval": aligned(static["evaluation"], graph["evaluation"]),
            "graph_static_steady_ratio": steady, "static_graph_full_wall_ratio": full,
            "passes": active and exact_training and exact_state and exact_eval and steady >= 1.10 and full >= 1.03}


def audit(manifest, evidence, receipts):
    records = evidence["cases"]
    require(records and set(records) == set(receipts), "no measured cases or receipt coverage mismatch")
    eligible = {f"{seed}-{arm}" for seed in manifest["seeds"] for arm in manifest["arm_order"][str(seed)]}
    require(set(records) <= eligible, "unexpected case")
    device, = evidence["runtime"]["cuda_devices"].values()
    require(device["name"] == "NVIDIA RTX A6000" and "uuid_sha256" not in device, "unexpected device record")
    blocks = evidence["blocks"]
    require(set(blocks) <= set(manifest["arm_order"]), "unexpected measured block")
    observed = {f"{seed}-{arm}" for seed, block in blocks.items() for arm in block["completed_arms"]}
    require(observed == set(records), "block receipts differ from case coverage")
    for block in blocks.values():
        if block.get("paired_original_audit"):
            release = block["release"]
            require(block["status"] == "complete" and set(block["completed_arms"]) == {"static", "graph"} and
                    release["handles_exited"] and release["memory_mib"] == 2 and
                    release["live_compute_contexts"] == 0 and release["cap_s"] == 180,
                    "invalid closed-pair or device release receipt")
    metrics = {key: audit_case_records(case, manifest, key, receipts[key]) for key, case in records.items()}
    pairs = {}
    for seed in manifest["seeds"]:
        static, graph = f"{seed}-static", f"{seed}-graph"
        if blocks.get(str(seed), {}).get("paired_original_audit"):
            pairs[seed] = audit_pair(records[static], records[graph], metrics[static], metrics[graph],
                                     receipts[static], receipts[graph])
    decision = len(pairs) == len(manifest["seeds"]) and all(pair["passes"] for pair in pairs.values())
    medians = {field: median(pair[field] for pair in pairs.values()) if pairs else None
               for field in ("graph_static_steady_ratio", "static_graph_full_wall_ratio")}
    return {"cases": metrics, "pairs": pairs, "blocks": blocks, "missing_cases": sorted(eligible - set(records)),
            "all_pairs_pass": decision, "paired_medians": medians}


def main():
    for line in (ROOT / "sha256sums.txt").read_text().splitlines():
        expected, filename = line.split("  ", 1)
        require(hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == expected, f"checksum mismatch: {filename}")
    original = json.loads((ROOT / "manifest.json").read_text())
    manifest = json.loads((ROOT / "runtime-manifest.json").read_text())
    preflight = json.loads((ROOT / "cache-capacity.json").read_text())
    max_prefix = max(n for lengths in preflight["prefix_lengths"].values() for n in lengths)
    required = max_prefix + original["cap"] - 1
    capacity = max(original["cache_capacity"], ((required + 127) // 128) * 128)
    require(preflight["max_prefix"] == max_prefix and preflight["minimum_cache_capacity"] == required and
            preflight["paired_cache_capacity"] == capacity and
            manifest == {**original, "cache_capacity": capacity}, "amendment changed more than the cache capacity")
    with gzip.open(ROOT / "measurements.json.gz", "rt") as file:
        evidence = json.load(file)
    checkpoints = json.loads((ROOT / "saved-state.json").read_text())
    print(json.dumps(audit(manifest, evidence, checkpoints), indent=2))


if __name__ == "__main__":
    main()

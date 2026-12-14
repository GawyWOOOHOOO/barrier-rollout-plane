"""Audit the exported GSM8K evidence offline with Python 3.10+."""
import csv
from decimal import Decimal
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys


ROOT = Path(__file__).resolve().parent
NUMBER = r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
BARE = re.compile(r"(?:Final answer:\s*)?\$?" + NUMBER + r"\s*\.?", re.I)
ANGLE = re.compile(r"<\s*\$?" + NUMBER + r"\s*>\s*\.?")
BOXED = re.compile(r"(?:\$\$\s*)?\\boxed\{\s*\$?" + NUMBER + r"\s*\}(?:\s*\$\$)?\s*\.?")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def scores(text, answer):
    clean = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    lines = clean.splitlines()
    match = BARE.fullmatch(lines[-1].strip()) if lines else None
    prediction = match[1].replace(",", "") if match else None
    correct = prediction is not None and Decimal(prediction) == Decimal(answer)
    fields = re.split(r"^\s*Final answer:\s*", clean, flags=re.I | re.M)
    for label, pattern in (("angle", ANGLE), ("boxed", BOXED)):
        match = pattern.fullmatch(fields[-1]) if len(fields) > 1 else None
        if match:
            wrapped = match[1].replace(",", "")
            return prediction, correct, label, wrapped, Decimal(wrapped) == Decimal(answer)
    return prediction, correct, None, None, False


def token_count(sample, cap):
    length = len(sample["token_ids"])
    require(0 < length <= cap and (sample["stop_reason"] == "eos" or
            (sample["stop_reason"] == "length" and length == cap)), "invalid termination")
    require(len(sample["behavior_logprobs"]) == length and
            all(math.isfinite(x) and x <= 0 for x in sample["behavior_logprobs"]), "invalid logprobs")
    return length


def task_rows(case, manifest):
    groups = []
    width = manifest["width"]
    for window in case["history"]:
        step = window["update"]
        phase = "warmup" if step < manifest["warmup"] else "steady"
        groups.append((phase, step, window["samples"], manifest["train"][width * step:width * (step + 1)]))
    groups.append(("eval", "", case["evaluation"], manifest["eval"]))
    for phase, step, samples, tasks in groups:
        for sample, task in zip(samples, tasks, strict=True):
            pred, correct, wrapper, wrapped, wrapped_correct = scores(sample["text"], task["answer"])
            require(sample["task_id"] == task["task_id"] and sample["prediction"] == pred and
                    sample["valid_format"] == (pred is not None) and sample["reward"] == correct,
                    "frozen grader mismatch")
            yield dict(seed=case["seed"], arm=case["arm"], phase=phase, update=step,
                       task_id=task["task_id"], tokens=token_count(sample, manifest["cap"]),
                       stop=sample["stop_reason"], primary_parseable=pred is not None,
                       primary_prediction=pred, primary_reward=float(correct),
                       official_answer=task["answer"], posthoc_wrapper=wrapper,
                       posthoc_prediction=wrapped, posthoc_wrapper_correct=wrapped_correct)


def check_capture(record, arm, manifest):
    setup = record["setup"]
    if arm == "graph":
        require(len(setup) == 1 and setup[0]["batch_width"] == manifest["width"] and
                setup[0]["cache_capacity"] == manifest["cache_capacity"] and
                setup[0]["capture_seconds"] > 0 and setup[0]["warmup_seconds"] > 0, "wrong graph capture")
    else:
        require(not setup, "unexpected eager capture")


def compare(left, right):
    largest = 0
    exact = 0
    for a, b in zip(left, right, strict=True):
        fields = ("token_ids", "stop_reason", "text")
        require(all(a[key] == b[key] for key in fields), "different sampled work")
        exact += a["behavior_logprobs"] == b["behavior_logprobs"]
        largest = max(largest, *(abs(x - y) for x, y in
                  zip(a["behavior_logprobs"], b["behavior_logprobs"], strict=True)))
    return {"samples": len(left), "exact_logprobs": exact, "max_abs_logprob_gap": largest}


def audit_case(case, manifest, key, saved):
    width = manifest["width"]
    seed, arm = key.split("-")
    expected_run = digest({"manifest_sha256": digest(manifest), "seed": int(seed)})
    require(case["run_id"] == expected_run and case["seed"] == int(seed) and case["arm"] == arm and
            case["width"] == width, "case identity differs from frozen manifest")
    check_capture(case, arm, manifest)
    windows = case["history"]
    require(len(windows) == manifest["warmup"] + manifest["timed"], "missing updates")
    adapter = case["initial_adapter_sha256"]
    all_ids = []
    changes = []
    for i, window in enumerate(windows):
        policy = f"{i}:{adapter}"
        require(window["update"] == i and window["policy_id"] == policy and
                len(window["samples"]) == width, "invalid policy lineage")
        for j, sample in enumerate(window["samples"]):
            sid = digest([expected_run, policy, f"{i}:{j}"])
            require(sample["sample_id"] == sid and sample["ordinal"] == j and sample["policy_id"] == policy and
                    sample["version_lag"] == 0 and 0 <= sample["replay_max_abs_error"] <= manifest["replay_atol"],
                    "invalid acceptance or replay")
            all_ids.append(sid)
        require(window["accepted_tokens"] == sum(len(s["token_ids"]) for s in window["samples"]) and
                0 < window["generation_s"] <= window["window_s"] and
                math.isfinite(window["grad_norm"]) and window["grad_norm"] >= 0, "invalid tokens, timing, or gradient")
        changes.append(window["grad_norm"] > 0 and adapter != window["next_adapter_sha256"])
        adapter = window["next_adapter_sha256"]
    require(len(set(all_ids)) == len(all_ids) and adapter == case["final_adapter_sha256"], "invalid final acceptance")
    require(saved == {"version": len(windows), "adapter_sha256": adapter,
                     "optimizer_sha256": windows[-1]["optimizer_sha256"]}, "state receipt mismatch")
    timed = windows[manifest["warmup"]:]
    require(case["steady_tokens"] == sum(w["accepted_tokens"] for w in timed) and
            math.isclose(case["steady_generation_s"], sum(w["generation_s"] for w in timed)) and
            0 < sum(w["window_s"] for w in timed) <= case["steady_s"] <= case["full_s"], "invalid timing total")
    return {"steady_tokens": case["steady_tokens"], "steady_s": case["steady_s"],
            "steady_tokens_per_s": case["steady_tokens"] / case["steady_s"],
            "full_s": case["full_s"], "generation_s": case["steady_generation_s"],
            "capture_s": case["setup"][0]["capture_seconds"] if case["setup"] else None,
            "positive_gradients": sum(w["grad_norm"] > 0 for w in windows),
            "effective_timed_updates": sum(changes[manifest["warmup"]:]),
            "max_replay_error": max(s["replay_max_abs_error"] for w in windows for s in w["samples"])}


def audit(manifest, evidence, saved):
    for line in (ROOT / "sha256sums.txt").read_text().splitlines():
        expected, file = line.split("  ", 1)
        require(hashlib.sha256((ROOT / file).read_bytes()).hexdigest() == expected, f"checksum mismatch: {file}")
    cases = evidence["cases"]
    smoke = evidence["smoke"]
    arms = ("dynamic", "static", "graph")
    expected_keys = {f"{seed}-{arm}" for seed in manifest["seeds"] for arm in arms}
    require(set(cases) == set(saved) == expected_keys and set(smoke) == set(arms), "incorrect matrix coverage")
    rt = evidence["runtime"]
    device, = rt["cuda_devices"].values()
    require(device["name"] == "NVIDIA RTX A6000" and "uuid_sha256" not in device, "unexpected device evidence")
    for item in (*cases.values(), *smoke.values()):
        require(item["manifest_sha256"] == digest(manifest) and
                item["model_revision"] == manifest["model_revision"], "case provenance mismatch")
    for arm, item in smoke.items():
        check_capture(item, arm, manifest)
        require(item["mode"] == arm and len(item["payloads"]) == 8, "wrong smoke workload")
        for sample in item["payloads"]:
            token_count(sample, 40)
    smoke_gaps = {arm: compare(smoke[arm]["payloads"], smoke["graph"]["payloads"]) for arm in arms[:2]}
    require(smoke_gaps["static"]["exact_logprobs"] == 8 and
            smoke_gaps["dynamic"]["max_abs_logprob_gap"] <= manifest["replay_atol"], "smoke admission failed")

    metrics = {}
    outcomes = []
    pairs = {}
    for seed in manifest["seeds"]:
        for arm in manifest["arm_order"][str(seed)]:
            key = f"{seed}-{arm}"
            metrics[key] = audit_case(cases[key], manifest, key, saved[key])
            outcomes.extend(task_rows(cases[key], manifest))
        graph = cases[f"{seed}-graph"]
        for arm in arms[:2]:
            key = f"{seed}-{arm}"
            eager = cases[key]
            left = [s for w in eager["history"] for s in w["samples"]]
            right = [s for w in graph["history"] for s in w["samples"]]
            train = compare(left, right)
            evaluation = compare(eager["evaluation"], graph["evaluation"])
            state_fields = ("policy_id", "next_adapter_sha256", "optimizer_sha256")
            matches = sum(all(a[k] == b[k] for k in state_fields)
                          for a, b in zip(eager["history"], graph["history"], strict=True))
            g = metrics[f"{seed}-graph"]
            e = metrics[key]
            pairs[key] = {"steady_ratio": g["steady_tokens_per_s"] / e["steady_tokens_per_s"],
                          "full_wall_ratio": e["full_s"] / g["full_s"], "training": train,
                          "eval": evaluation, "state_update_matches": matches,
                          "exact_evaluation_record": eager["evaluation"] == graph["evaluation"]}
    strict = all(pairs[f"{seed}-dynamic"]["steady_ratio"] > 1.03 and
                 pairs[f"{seed}-dynamic"]["state_update_matches"] == manifest["warmup"] + manifest["timed"] and
                 pairs[f"{seed}-dynamic"]["exact_evaluation_record"] and
                 pairs[f"{seed}-dynamic"]["training"]["max_abs_logprob_gap"] <= manifest["replay_atol"] and
                 metrics[f"{seed}-graph"]["effective_timed_updates"] == manifest["timed"] for seed in manifest["seeds"])
    medians = {arm: {metric: median(pairs[f"{seed}-{arm}"][metric] for seed in manifest["seeds"])
                     for metric in ("steady_ratio", "full_wall_ratio")} for arm in arms[:2]}
    return {"cases": metrics, "pairs": pairs, "medians": medians, "strict_practical_win": strict,
            "smoke": smoke_gaps}, outcomes


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    with gzip.open(ROOT / "measurements.json.gz", "rt") as file:
        evidence = json.load(file)
    saved = json.loads((ROOT / "saved-state.json").read_text())
    metrics, outcomes = audit(manifest, evidence, saved)
    if sys.argv[1:] == ["--tasks"]:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(outcomes[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(outcomes)
    elif not sys.argv[1:]:
        print(json.dumps(metrics, indent=2))
    else:
        raise SystemExit("usage: verify.py [--tasks]")


if __name__ == "__main__":
    main()

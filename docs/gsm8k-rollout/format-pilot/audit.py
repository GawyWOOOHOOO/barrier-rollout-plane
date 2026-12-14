"""Regrade public pilot observations without PyTorch, model weights or SQLite."""
import hashlib
import json
import math
from pathlib import Path

from grader import evaluate


ROOT = Path(__file__).resolve().parent
MANIFEST_SHA = "04d8bbfe87ced7e3b7601c60cab8f2ea52803b0bca561562ffdaeb4bcd254041"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def audit():
    for line in (ROOT / "sha256sums.txt").read_text().splitlines():
        expected, filename = line.split("  ", 1)
        require(hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == expected,
                f"checksum mismatch in {filename}")
    manifest_bytes = (ROOT / "manifest.json").read_bytes()
    require(hashlib.sha256(manifest_bytes).hexdigest() == MANIFEST_SHA, "pilot manifest changed")
    manifest = json.loads(manifest_bytes)
    original = ROOT.parent / "manifest.json"
    require(hashlib.sha256(original.read_bytes()).hexdigest() == manifest["excluded_manifest_sha256"],
            "original manifest changed")
    m_sha = digest(manifest)
    run_id = digest({"manifest_sha256": m_sha, "seed": 131})
    case = json.loads((ROOT / "observations.json").read_text())
    receipt = json.loads((ROOT / "verification.json").read_text())
    require((case["seed"], case["arm"], case["width"], case["setup"]) == (131, "dynamic", 8, [])
            and case["manifest_sha256"] == m_sha and case["run_id"] == run_id
            and case["model_revision"] == manifest["model_revision"],
            "wrong workload or runtime arm")

    def check_grade(sample, task):
        n = sample["tokens"]
        require(sample["task_id"] == task["task_id"] and 0 < n <= manifest["cap"] and
                (sample["stop_reason"] == "eos" or
                 (sample["stop_reason"] == "length" and n == manifest["cap"])), "wrong task or termination")
        grade = evaluate(task, sample["text"])
        require(all(sample[key] == value for key, value in grade.items()), "regrading mismatch")
        return grade

    adapter = case["initial_adapter_sha256"]
    records = []
    accepted = set()
    errors = []
    windows = case["history"]
    require(len(windows) == 3, "expected one warmup and two timed updates")
    for step, window in enumerate(windows):
        policy = f"{step}:{adapter}"
        require((window["update"], window["policy_id"]) == (step, policy), "broken policy lineage")
        grades = []
        tasks = manifest["train"][8 * step:8 * (step + 1)]
        for ordinal, (sample, task) in enumerate(zip(window["samples"], tasks, strict=True)):
            sid = digest([run_id, policy, f"{step}:{ordinal}"])
            error = sample["replay_max_abs_error"]
            require((sample["sample_id"], sample["ordinal"], sample["policy_id"],
                     sample["version_lag"]) == (sid, ordinal, policy, 0) and sid not in accepted
                    and 0 <= error <= manifest["replay_atol"], "invalid acceptance or replay")
            accepted.add(sid)
            errors.append(error)
            grades.append(check_grade(sample, task))
        grad = window["grad_norm"]
        require(math.isfinite(grad) and grad >= 0 and
                window["accepted_tokens"] == sum(s["tokens"] for s in window["samples"])
                and 0 < window["generation_s"] <= window["window_s"], "invalid gradient, tokens or time")
        next_adapter = window["next_adapter_sha256"]
        records.append({"step": step, "timed": step > 0, "correct": int(sum(g["reward"] for g in grades)),
                        "parseable": sum(g["valid_format"] for g in grades),
                        "gradient_norm": grad, "adapter_changed": adapter != next_adapter})
        adapter = next_adapter
    require(len(accepted) == 24 and len(case["evaluation"]) == 8, "wrong sample count")
    diagnostics = [check_grade(sample, task) for sample, task in
                   zip(case["evaluation"], manifest["eval"], strict=True)]
    adam_nonzero = receipt["checkpoint_adam_second_moment_nonzero"]
    gate = adam_nonzero and any(row["timed"] and row["correct"] > 0 and row["gradient_norm"] > 0
                                and row["adapter_changed"] for row in records)
    require(adapter == case["final_adapter_sha256"], "invalid final adapter")
    recomputed = {"train_updates": records, "timed_update_gate_met": gate,
                  "checkpoint_adapter_sha256": adapter,
                  "checkpoint_adam_sha256": windows[-1]["optimizer_sha256"],
                  "checkpoint_adam_second_moment_nonzero": adam_nonzero, "accepted_samples": len(accepted),
                  "train_diagnostic_only": {"correct": int(sum(g["reward"] for g in diagnostics)),
                                            "parseable": sum(g["valid_format"] for g in diagnostics),
                                            "total": len(diagnostics)}}
    require(recomputed == receipt, "receipt mismatch")
    require(case["steady_tokens"] == sum(w["accepted_tokens"] for w in windows[1:])
            and 0 < sum(w["window_s"] for w in windows[1:]) <= case["steady_s"] <= case["full_s"],
            "invalid steady interval")
    return {**recomputed, "max_reported_replay_error": max(errors), "steady_tokens": case["steady_tokens"],
            "steady_s": case["steady_s"], "full_s": case["full_s"]}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))

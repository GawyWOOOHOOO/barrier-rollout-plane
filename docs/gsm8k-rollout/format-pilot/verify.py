"""Regrade the journal, check SQLite acceptance and rehash persisted state."""
import argparse
import json
from pathlib import Path
import sqlite3

from grader import evaluate


def require(condition, description):
    if not condition:
        raise ValueError(description)


def verify(root):
    import torch

    from rollout_plane.store import sample_id_for
    from rollout_plane.window_v2 import _digest, tensor_bytes_sha256
    from scripts.decode_study import digest

    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    result = json.loads((root / "result.json").read_text())
    history = result["history"]
    journal = [json.loads(line) for line in (root / "windows.jsonl").read_text().splitlines()]
    require(journal == history and len(history) == 3, "incomplete or divergent journal")
    identity = {"manifest_sha256": digest(manifest), "seed": 131}
    require(result["run_id"] == digest(identity) and result["manifest_sha256"] == digest(manifest),
            "unexpected run identity")
    previous = result["initial_adapter_sha256"]
    accepted = {}
    summaries = []
    for step, window in enumerate(history):
        policy_id = f"{step}:{previous}"
        require((window["update"], window["policy_id"]) == (step, policy_id), "policy chain changed")
        rewards = []
        formats = []
        for ordinal, (sample, task) in enumerate(zip(
            window["samples"], manifest["train"][8 * step:8 * (step + 1)], strict=True
        )):
            sample_id = sample_id_for(result["run_id"], policy_id, f"{step}:{ordinal}")
            require(sample["sample_id"] == sample_id and sample_id not in accepted
                    and sample["policy_id"] == policy_id and sample["version_lag"] == 0
                    and sample["ordinal"] == ordinal
                    and 0 <= sample["replay_max_abs_error"] <= manifest["replay_atol"],
                    "invalid admitted sample")
            accepted[sample_id] = policy_id
            rewards.append(check_sample(sample, task)["reward"])
            formats.append(sample["valid_format"])
        changed = window["next_adapter_sha256"] != previous
        summaries.append({
            "step": step, "timed": step > 0, "correct": int(sum(rewards)), "parseable": sum(formats),
            "gradient_norm": window["grad_norm"], "adapter_changed": changed,
        })
        previous = window["next_adapter_sha256"]
    with sqlite3.connect((root / "rollouts.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("SELECT sample_id, policy_id, run_id, state, attempt FROM samples").fetchall()
        require(len(rows) == 24 and all(accepted.get(sid) == pid and run == result["run_id"]
                and status == "accepted" and attempt == 1 for sid, pid, run, status, attempt in rows),
                "SQLite acceptance differs from journal")
        events = db.execute("SELECT sample_id FROM events WHERE kind='accepted'").fetchall()
        require(sorted(sid for sid, in events) == sorted(accepted), "acceptance event counts differ")
    require(previous == result["final_adapter_sha256"], "final adapter differs from policy chain")
    for filename in ("adapter.pt", "checkpoint.pt"):
        saved = torch.load(root / filename, weights_only=True, map_location="cpu")
        require(saved["run_id"] == result["run_id"] and saved["version"] == len(history)
                and saved["revision"] == manifest["model_revision"]
                and tensor_bytes_sha256(saved["adapter"]) == previous, f"invalid {filename}")
    state = saved["optimizer"]
    tensors = {f"{index}/{name}": value for index, row in state["state"].items()
               for name, value in row.items()}
    adam_hash = _digest([state["param_groups"], tensor_bytes_sha256(tensors)])
    require(adam_hash == history[-1]["optimizer_sha256"], "optimizer digest mismatch")
    adam_nonzero = any(row["exp_avg_sq"].count_nonzero().item() for row in state["state"].values())
    diagnostics = [check_sample(sample, task) for sample, task in
                   zip(result["evaluation"], manifest["eval"], strict=True)]
    return {
        "train_updates": summaries,
        "timed_update_gate_met": any(row["timed"] and row["correct"] > 0 and row["gradient_norm"] > 0
                                     and row["adapter_changed"] for row in summaries) and adam_nonzero,
        "checkpoint_adapter_sha256": previous, "checkpoint_adam_sha256": adam_hash,
        "checkpoint_adam_second_moment_nonzero": adam_nonzero,
        "accepted_samples": len(accepted),
        "train_diagnostic_only": {"correct": int(sum(row["reward"] for row in diagnostics)),
                                  "parseable": sum(row["valid_format"] for row in diagnostics),
                                  "total": len(diagnostics)},
    }


def check_sample(sample, task):
    require(sample["task_id"] == task["task_id"], "unexpected sampled task")
    grade = evaluate(task, sample["text"])
    require(all(sample[key] == value for key, value in grade.items()), "regrading mismatch")
    return grade


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root), indent=2))

"""Audit one closed static-eager and CUDA Graph pair."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from grader import evaluate
from scripts import audit_decode

MANIFEST = Path(__file__).with_name("runtime-manifest.json")
ARMS = ("static", "graph")


def effective_steps(result, warmup):
    previous = result["initial_adapter_sha256"]
    effective = []
    for row in result["history"]:
        current = row["next_adapter_sha256"]
        if (row["update"] >= warmup and row["grad_norm"] > 0 and current != previous
                and any(sample["reward"] > 0 for sample in row["samples"])):
            effective.append(row["update"])
        previous = current
    return effective


def rehash(paths):
    import torch

    from check_saved_state import check

    receipts = {}
    for arm, path in paths.items():
        receipt = check(path / "result.json")
        state = torch.load(path / "checkpoint.pt", weights_only=True, map_location="cpu")["optimizer"]["state"]
        receipt["adam_second_moment_nonzero"] = any(
            row["exp_avg_sq"].count_nonzero().item() > 0 for row in state.values()
        )
        receipts[arm] = receipt
    return receipts


def verify_pair(root, seed, receipts=None):
    manifest = audit_decode.read(MANIFEST)
    paths = {arm: root / f"{seed}-{arm}" for arm in ARMS}
    if not (root / "matrix-completed").is_file():
        raise ValueError("both frozen arms must finish before comparison")
    runtime = audit_decode.fingerprint(audit_decode.read(paths["static"] / "result.json"))
    with patch.object(audit_decode, "evaluate", evaluate):
        pairs = {arm: audit_decode.audit_case(path, manifest, arm, seed, runtime)
                 for arm, path in paths.items()}
    receipts = rehash(paths) if receipts is None else receipts
    for arm, (result, _) in pairs.items():
        receipt = receipts[arm]
        if (receipt["version"] != len(result["history"])
                or receipt["adapter_sha256"] != result["final_adapter_sha256"]
                or receipt["optimizer_sha256"] != result["history"][-1]["optimizer_sha256"]):
            raise ValueError(f"{arm} checkpoint rehash differs from its journal")
    static, graph = (pairs[arm][0] for arm in ARMS)
    comparison = audit_decode.compare_cases(static, graph)
    exact_training = all(left["samples"] == right["samples"]
                         and left["grad_norm"] == right["grad_norm"]
                         for left, right in zip(static["history"], graph["history"], strict=True))
    exact_state = (static["initial_adapter_sha256"] == graph["initial_adapter_sha256"]
                   and comparison["state_updates_matching"] == 3
                   and receipts["static"] == receipts["graph"])
    steps = {arm: effective_steps(result, manifest["warmup"]) for arm, (result, _) in pairs.items()}
    active = all(steps[arm] and receipts[arm]["adam_second_moment_nonzero"] for arm in ARMS)
    stats = {arm: pairs[arm][1] for arm in ARMS}
    steady = stats["graph"]["steady_tps"] / stats["static"]["steady_tps"]
    inverse_full = static["full_s"] / graph["full_s"]
    return {
        "seed": seed, "arm_order": manifest["arm_order"][str(seed)], "runtime_fingerprint": runtime,
        "stats": stats, "paired": comparison, "exact_training_records": exact_training,
        "exact_state": exact_state, "effective_timed_steps": steps, "effective_update_gate": active,
        "heldout": {
            arm: {"correct": int(sum(row["reward"] for row in result["evaluation"])),
                  "parseable": sum(row["valid_format"] for row in result["evaluation"]),
                  "total": len(result["evaluation"])}
            for arm, (result, _) in pairs.items()
        },
        "checkpoints": receipts, "graph_static_steady_ratio": steady,
        "static_graph_full_wall_ratio": inverse_full,
        "passes": bool(active and exact_training and exact_state and comparison["exact_evaluation"]
                       and steady >= 1.10 and inverse_full >= 1.03),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(verify_pair(args.pair, args.seed), indent=2))

"""Verify the final persisted LoRA and Adam payloads on CPU."""
import argparse
import json
from pathlib import Path

import torch

from rollout_plane.window_v2 import _digest, tensor_bytes_sha256


def check(result_path):
    result = json.loads(result_path.read_text())
    directory = result_path.parent
    final = result["history"][-1]
    checkpoint = torch.load(directory / "checkpoint.pt", weights_only=True, map_location="cpu")
    adapter = torch.load(directory / "adapter.pt", weights_only=True, map_location="cpu")
    for saved in (checkpoint, adapter):
        assert saved["version"] == len(result["history"])
        assert saved["run_id"] == result["run_id"]
        assert saved["revision"] == result["model_revision"]
        adapter_digest = tensor_bytes_sha256(saved["adapter"])
        assert adapter_digest == result["final_adapter_sha256"] == final["next_adapter_sha256"]
    state = checkpoint["optimizer"]
    tensors = {f"{idx}/{name}": tensor for idx, row in state["state"].items()
               for name, tensor in row.items()}
    optimizer_digest = _digest([state["param_groups"], tensor_bytes_sha256(tensors)])
    assert optimizer_digest == final["optimizer_sha256"]
    return {"version": checkpoint["version"], "adapter_sha256": adapter_digest,
            "optimizer_sha256": optimizer_digest}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--run", help="rehash one completed block under run_root")
    args = parser.parse_args()
    if args.run is not None and (Path(args.run).name != args.run or not args.run):
        parser.error("--run must be a block directory name")
    runs = [args.run_root / args.run] if args.run is not None else args.run_root.iterdir()
    results = sorted(p for run in runs for p in run.glob("*/result.json"))
    if not results:
        raise ValueError("expected result.json files at <phase>/<case>/result.json")
    print(json.dumps({str(p.parent.relative_to(args.run_root)): check(p) for p in results}, indent=2))

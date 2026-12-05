"""Real sequential inference under a frozen open-loop request schedule.

One nonpreemptive worker compares FIFO with observable-length ordering. Enqueue
timestamps are the frozen offered arrival times; jobs become eligible at those
times even while the worker is busy. Model loading, hashing, and one fixed
long-budget warmup are excluded from the measured interval. This reference
backend does full-prefix decoding and does not claim a production serving gain.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import torch

from .scheduling import QueuePolicy, Request, RequestTrace, summarize_traces
from .train import backend, configure


def load_manifest(path):
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    if type(cfg["seed"]) is not int or type(cfg["count"]) is not int or cfg["count"] < 1:
        raise ValueError("seed and positive count must be integers")
    rows = cfg["requests"]
    if len(rows) != cfg["count"]:
        raise ValueError("request count disagrees with manifest")
    normalized = []
    for i, row in enumerate(rows):
        cls = row.get("class", row.get("request_class"))
        offset = row["arrival_offset_s"]
        if not isinstance(cls, str) or not cls:
            raise ValueError("request class must be a nonempty string")
        if type(row["output_budget"]) is not int or row["output_budget"] <= 0:
            raise ValueError("output budget must be a positive integer")
        if not math.isfinite(offset) or offset < 0:
            raise ValueError("arrival offset must be finite and nonnegative")
        if not isinstance(row["request_id"], str) or not row["request_id"]:
            raise ValueError("request ID must be a nonempty string")
        normalized.append({**row, "class": cls, "prompt": [8, 9 + i % 2, i % 8, 11],
                           "sample_seed": cfg["seed"] * 100000 + i})
    if len({r["request_id"] for r in normalized}) != len(normalized):
        raise ValueError("request IDs must be unique")
    QueuePolicy("length_aging", cfg["class_means"], cfg["aging_s"])
    return cfg, normalized, hashlib.sha256(raw).hexdigest()


def run(args):
    configure()
    cfg, rows, manifest_hash = load_manifest(args.config)
    if cfg.get("backend", args.backend) != args.backend:
        raise ValueError("manifest backend does not match requested backend")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    # Record inputs before loading model; incomplete runs retain a checkpoint of
    # their intended workload and cannot accidentally overwrite prior evidence.
    (out / "manifest.json").write_text(json.dumps({"config": cfg, "resolved_requests": rows,
                                                   "manifest_sha256": manifest_hash}, indent=2))
    api = backend(args.backend)
    model = api.make_model(cfg["seed"], device=args.device)
    policy_hash = model.policy_hash()
    api.sample(model, rows[0]["prompt"], max(r["output_budget"] for r in rows),
               cfg["seed"] + 900000001)
    if str(model.device).startswith("cuda"):
        torch.cuda.synchronize(model.device)
    selector = QueuePolicy(args.policy, cfg["class_means"], cfg["aging_s"])
    origin = time.perf_counter()
    pending = [Request(r["request_id"], r["class"], r["output_budget"],
                       origin + r["arrival_offset_s"]) for r in rows]
    by_id = {r["request_id"]: r for r in rows}
    traces, evidence = [], []
    while pending:
        now = time.perf_counter()
        index = selector.pick_index(pending, now)
        if index is None:
            delay = min(r.enqueued_at for r in pending) - now
            time.sleep(max(0, min(delay, 0.01)))
            continue
        request = pending.pop(index)
        row = by_id[request.request_id]
        dispatched = time.perf_counter()
        error = None
        payload = {"token_ids": [], "behavior_logprobs": [], "token_timestamps": []}
        try:
            payload = api.sample(model, row["prompt"], request.output_budget, row["sample_seed"])
            if len(payload["token_ids"]) != request.output_budget:
                raise ValueError("backend returned wrong token budget")
            if len(payload.get("token_timestamps", [])) != len(payload["token_ids"]):
                raise ValueError("backend must supply measured per-token timestamps")
        except Exception as exc:
            # Retain failures in denominators. Exception messages may include
            # private model/cache paths, so export only the exception class.
            error = type(exc).__name__
        completed = time.perf_counter()
        timestamps = payload.get("token_timestamps", [])
        tokens = payload["token_ids"]
        trace = RequestTrace(
            request_id=request.request_id, request_class=request.request_class,
            enqueued_at=request.enqueued_at - origin, dispatched_at=dispatched - origin,
            first_token_at=timestamps[0] - origin if timestamps else None,
            completed_at=completed - origin, output_tokens=len(tokens),
            accepted_tokens=len(tokens) if error is None else 0, error=error)
        traces.append(trace)
        evidence.append({"request_id": request.request_id, "prompt": row["prompt"],
                         "sample_seed": row["sample_seed"], "token_ids": tokens,
                         "behavior_logprobs": payload["behavior_logprobs"],
                         "token_timestamps": [t - origin for t in timestamps]})
    measured_end = time.perf_counter()
    final_hash = model.policy_hash()
    if final_hash != policy_hash:
        raise RuntimeError("inference modified the frozen policy")
    result = {
        "schema": 1, "backend": args.backend, "policy": args.policy,
        "manifest_sha256": manifest_hash, "initial_policy_sha256": policy_hash,
        "final_policy_sha256": final_hash,
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "cuda": torch.version.cuda, "device_type": model.device.type,
                    "device_name": torch.cuda.get_device_name(model.device) if model.device.type == "cuda" else "CPU",
                    "dtype": str(next(model.parameters()).dtype), "threads": torch.get_num_threads(),
                    "worker_count": 1, "nonpreemptive": True},
        "measurement": {"enqueue_semantics": "frozen offered arrival; eligibility gated by monotonic clock",
                        "prefill_timing": "unavailable; first forward included in TTFT",
                        "token_timing": "host perf_counter after sampling and logprob scalar synchronization",
                        "warmup": "one maximum-budget request before measured interval",
                        "measured_wall_s": measured_end - origin},
        "metrics": summarize_traces(traces), "traces": [t.to_dict() for t in traces],
        "samples": evidence,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"policy": args.policy, "backend": args.backend, "metrics": result["metrics"]}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/serving.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=["tiny", "hf"], default="tiny")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--policy", choices=["fifo", "length_aging"], required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

"""Export compact operator evidence without private profiler paths or traces."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from rollout_plane.train import backend, configure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--backend", choices=["tiny", "hf"], default="tiny")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    configure()
    api = backend(a.backend)
    model = api.make_model(5, a.device)
    prompt = [8, 10, 3, 11]
    sample = api.sample(model, prompt, 8, 500001)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if a.device.startswith("cuda"):
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
        logp = api.score(model, prompt, sample["token_ids"])
        (-api.reward(prompt, sample["token_ids"]) * logp.sum()).backward()
        if a.device.startswith("cuda"):
            torch.cuda.synchronize()
    events = []
    for e in prof.key_averages():
        events.append({"operator": e.key, "calls": e.count,
                       "self_cpu_us": e.self_cpu_time_total,
                       "self_device_us": getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0)),
                       "total_cpu_us": e.cpu_time_total})
    events.sort(key=lambda x: x["self_device_us"] or x["self_cpu_us"], reverse=True)
    result = {"backend": a.backend, "device": a.device,
              "model_policy_sha256": model.policy_hash(), "tokens_scored": 8,
              "forward_contract": "one full-prefix model forward per scored token; no KV cache",
              "operators": events[:30],
              "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if a.device.startswith("cuda") else None,
              "timing_scope": "one warmed eight-token trajectory score and backward; profiler overhead included"}
    Path(a.output).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

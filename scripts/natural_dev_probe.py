"""Bounded, train-only exact-policy preflight for the frozen HF adapter."""

import argparse
import json
import math
from pathlib import Path

import torch

from rollout_plane.tasks_v2 import evaluate
from rollout_plane.text_policy_v2 import make_policy
from rollout_plane.window_v2 import _configure

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--manifest", required=True, type=Path)
parser.add_argument("--learner-device", default="cpu")
parser.add_argument("--rollout-device", default="cpu")
args = parser.parse_args()

_configure()
manifest = json.loads(args.manifest.read_text())
tasks = manifest["taskset"]["train"]
caps = manifest["token_caps"]
seed = manifest["seeds"][0]
learner = make_policy("hf", seed, args.learner_device).eval()
worker = make_policy("hf", seed, args.rollout_device).eval()
initial_hash = learner.policy_hash()
assert worker.policy_hash() == initial_hash, "initial policy hash mismatch"
optimizer = torch.optim.Adam(
    [parameter for parameter in learner.parameters() if parameter.requires_grad],
    lr=manifest["learning_rate"],
)
rows = []
for ordinal, (task, cap) in enumerate(zip(tasks[:len(caps)], caps, strict=True)):
    prompt = task["prompt"]
    payload = worker.sample(prompt, cap, seed * 100000 + ordinal)
    learner.validate_sample(prompt, payload, cap)
    scores = learner.score(prompt, payload["token_ids"])
    behavior = scores.new_tensor(payload["behavior_logprobs"])
    error = float((scores.detach().float() - behavior.float()).abs().max())
    assert math.isfinite(error) and error <= manifest["behavior_logprob_atol"], error
    verdict = evaluate(task, payload["text"])
    (-verdict["reward"] * scores.sum() / len(caps)).backward()
    rows.append({"task_id": task["task_id"], "cap": cap, **payload, **verdict, "parity_error": error})

assert learner.policy_hash() == initial_hash, "weights changed before barrier"
grad_norm = float(torch.nn.utils.clip_grad_norm_(
    learner.parameters(), manifest["gradient_clip"], error_if_nonfinite=True
))
optimizer.step()
changed = learner.policy_hash() != initial_hash
positive = sum(row["reward"] for row in rows)
print(json.dumps({"split": "train", "seed": seed, "samples": rows,
                  "grad_norm": grad_norm, "weights_changed": changed}, indent=2))
if not (positive and grad_norm > 0 and changed):
    parser.exit(2, "Dev reward/optimizer admission failed. Inspect recorded train-only trajectories.\n")

"""One frozen rollout policy, durable samples, one REINFORCE step per barrier.

Overlap means backward on ready trajectories while a frozen replica generates
the remainder. No sample from version k is used after the k->k+1 optimizer step.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import signal
import time
import uuid

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from .store import Store


def backend(name):
    if name == "tiny":
        from . import model
    elif name == "hf":
        from . import hf_model as model
    else:
        raise ValueError(name)
    return model


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_save(value, path):
    temp = Path(str(path) + ".tmp")
    torch.save(value, temp)
    with temp.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temp, path)
    directory = os.open(str(Path(path).parent), os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def generate_worker(db, checkpoint, run_id, policy, seed, device, config, fault_after_completion=0):
    configure()
    api = backend(config["backend"])
    model = api.make_model(seed, device=device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=False)["model"])
    model.eval()
    if model.policy_hash() != policy.split(":", 1)[1]:
        raise RuntimeError("worker checkpoint does not match requested policy")
    store = Store(db, capacity=config["queue_capacity"], lease_seconds=config["lease_seconds"])
    completed = 0
    while True:
        lease = store.claim("rollout-0", run_id, policy)
        if lease is None:
            # A prior process may have died with an unexpired lease. Wait for
            # its fencing deadline rather than mistaking it for an empty batch.
            active = store.db.execute("SELECT count(*) FROM samples WHERE run_id=? AND policy_id=? AND state='leased'", (run_id, policy)).fetchone()[0]
            if active:
                time.sleep(0.02)
                continue
            break
        req = lease.request
        started = time.monotonic()
        payload = api.sample(model, req["prompt"], req["length"], req["seed"])
        payload.update({"generation_start": started, "generation_end": time.monotonic(),
                        "prompt": req["prompt"], "seed": req["seed"]})
        store.complete(lease, payload)
        completed += 1
        if completed == fault_after_completion:
            os.kill(os.getpid(), signal.SIGKILL)


def evaluate(api, model, cfg):
    values = []
    greedy = []
    # A frozen prompt grid, separate sampling seeds from all training requests.
    for task in cfg["evaluation_tasks"]:
        for digit in cfg["evaluation_digits"]:
            for length in cfg["evaluation_lengths"]:
                prompt = [8, task, digit, 11]
                out = api.sample(model, prompt, length, cfg["evaluation_seed"] + len(values))
                values.append(api.reward(prompt, out["token_ids"]))
                with torch.no_grad():
                    tokens = api.greedy(model, prompt, length)
                greedy.append(api.reward(prompt, tokens))
    return {"sampled_reward": sum(values) / len(values),
            "greedy_reward": sum(greedy) / len(greedy), "prompts": len(values)}


def run(args):
    run_started = time.monotonic()
    configure()
    cfg = json.loads(Path(args.config).read_text())
    if args.updates is not None:
        cfg["updates"] = args.updates
    if args.backend is not None:
        cfg["backend"] = args.backend
    out = Path(args.output)
    if out.exists() and not args.resume:
        raise ValueError("output exists; use a fresh directory or --resume")
    out.mkdir(parents=True, exist_ok=True)
    api = backend(cfg["backend"])
    manifest = {"config": cfg, "seed": args.seed, "arm": args.arm,
                "learner_device": args.learner_device, "rollout_device": args.rollout_device}
    checkpoint = out / "checkpoint.pt"
    if args.resume:
        saved_manifest = json.loads((out / "manifest.json").read_text())
        if manifest != saved_manifest["manifest"]:
            raise ValueError("resume manifest mismatch")
        run_id = saved_manifest["run_id"]
    else:
        run_id = str(uuid.uuid4())
        (out / "manifest.json").write_text(json.dumps({"run_id": run_id, "manifest": manifest,
                                                       "manifest_sha256": digest(manifest)}, indent=2))
    model = api.make_model(args.seed, device=args.learner_device)
    model.eval()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg["learning_rate"])
    if args.resume:
        state = torch.load(checkpoint, map_location=args.learner_device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    else:
        state = {"next_update": 0, "history": [], "initial_eval": evaluate(api, model, cfg)}
        atomic_save({**state, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint)
    db = str(out / "rollouts.sqlite")
    store = Store(db, capacity=cfg["queue_capacity"], lease_seconds=cfg["lease_seconds"])
    store.register_run(run_id, manifest)
    ctx = mp.get_context("spawn")
    training_started = time.monotonic()
    segment_start_update = state["next_update"]
    for update in range(state["next_update"], cfg["updates"]):
        policy = f"{update}:{model.policy_hash()}"
        store.register_policy(run_id, policy, {"update": update})
        ids = []
        for i in range(cfg["samples_per_update"]):
            prompt = [8, 9 + ((i // 8 + update) % 2), (i + update * 3) % 8, 11]
            req = {"prompt": prompt,
                   "length": cfg["long_tokens"] if i % cfg["long_every"] == 0 else cfg["short_tokens"],
                   "seed": args.seed * 100000 + update * cfg["samples_per_update"] + i}
            ids.append(store.enqueue(run_id, policy, f"{update}:{i}", req))
        optimizer.zero_grad(set_to_none=True)
        began = time.monotonic()
        proc = ctx.Process(target=generate_worker,
                           args=(db, str(checkpoint), run_id, policy, args.seed, args.rollout_device, cfg, args.fault_after_completion))
        proc.start()
        waiting = backward = reward_sum = delta = tokens = 0
        try:
            if args.arm == "sync":
                t = time.monotonic()
                while proc.is_alive():
                    proc.join(timeout=0.05)
                waiting += time.monotonic() - t
                if proc.exitcode:
                    raise RuntimeError(f"rollout worker failed: {proc.exitcode}; rerun --resume")
            for sample_id in ids:
                t = time.monotonic()
                while True:
                    record = store.get(sample_id)
                    if record["state"] in ("completed", "accepted"):
                        break
                    if not proc.is_alive():
                        raise RuntimeError(f"rollout worker stopped before completion: {proc.exitcode}; resume")
                    time.sleep(0.002)
                waiting += time.monotonic() - t
                payload = record["payload"]
                t = time.monotonic()
                logp = api.score(model, payload["prompt"], payload["token_ids"])
                if not torch.isfinite(logp).all():
                    raise RuntimeError("nonfinite learner log probabilities")
                behavior = torch.tensor(payload["behavior_logprobs"], device=logp.device)
                mismatch = float((logp.detach().float() - behavior.float()).abs().max())
                delta = max(delta, mismatch)
                if mismatch > cfg["behavior_logprob_atol"]:
                    raise RuntimeError(f"behavior parity rejected: {mismatch}")
                r = api.reward(payload["prompt"], payload["token_ids"])
                (-r * logp.sum() / cfg["samples_per_update"]).backward()
                if logp.is_cuda:
                    torch.cuda.synchronize(logp.device)
                backward += time.monotonic() - t
                store.accept(sample_id, run_id, policy)
                tokens += len(payload["token_ids"])
                reward_sum += r
            proc.join(timeout=10)
            if proc.is_alive() or proc.exitcode:
                raise RuntimeError("worker did not exit cleanly")
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError("nonfinite gradients; checkpoint remains at prior barrier")
            optimizer.step()
            if args.learner_device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed = time.monotonic() - began
            row = {"update": update, "policy_id": policy, "next_policy_id": model.policy_hash(),
                   "consumed_sample_ids": ids,
                   "compute_window_s": elapsed, "learner_sample_wait_s": waiting,
                   "backward_s": backward, "accepted_tokens": tokens,
                   "compute_window_tokens_per_s": tokens / elapsed, "reward": reward_sum / len(ids),
                   "behavior_logprob_max_abs_error": delta, "version_lag": 0, "drops": 0}
            state["history"].append(row)
            state["next_update"] = update + 1
            atomic_save({**state, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint)
            print(json.dumps(row), flush=True)
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
    training_wall_s = time.monotonic() - training_started
    final_eval = evaluate(api, model, cfg)
    runtime = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
               "device": torch.cuda.get_device_name() if args.learner_device.startswith("cuda") else "CPU",
               "threads_per_process": 1, "backend": cfg["backend"],
               "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
               "parameters": sum(p.numel() for p in model.parameters())}
    result = {"run_id": run_id, "manifest_sha256": digest(manifest), "runtime": runtime,
              "initial_eval": state["initial_eval"], "final_eval": final_eval,
              "history": state["history"], "final_policy_id": model.policy_hash(),
              "training_wall_s": training_wall_s, "run_wall_s": time.monotonic() - run_started,
              "segment_start_update": segment_start_update,
              "accepted_tokens_per_training_s": sum(x["accepted_tokens"] for x in state["history"][segment_start_update:]) / training_wall_s,
              "resumed": args.resume}
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"result": str(out / "result.json"), "final_eval": final_eval}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--config", default="configs/experiment.json")
    p.add_argument("--backend", choices=["tiny", "hf"])
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--updates", type=int)
    p.add_argument("--arm", choices=["sync", "overlap"], default="sync")
    p.add_argument("--learner-device", default="cpu")
    p.add_argument("--rollout-device", default="cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--fault-after-completion", type=int, default=0,
                   help="SIGKILL owned rollout worker after N durable completions; resume without flag")
    run(p.parse_args())


if __name__ == "__main__":
    main()

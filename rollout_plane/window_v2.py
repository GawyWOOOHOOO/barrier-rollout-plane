"""Exact-policy text rollout windows with durable, canonical gradient replay.

Each window uses frozen replicas and one optimizer step after every trajectory.
Overlap changes when backward starts, never sample/gradient order or policy lag.
SQLite acceptance is not an optimizer commit: only checkpoint.pt commits a
window. Resuming replays the entire uncommitted window from its old checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from importlib import metadata
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import time
import uuid

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from .store import Store, canonical
from .tasks_v2 import evaluate, validate_taskset


class LearnerRestartRequired(RuntimeError):
    """Injected after acceptance/backward; prior barrier remains authoritative."""


def _digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _source_hashes():
    names = ("window_v2.py", "text_policy_v2.py", "tasks_v2.py", "store.py",
             "train.py", "hf_model.py", "model.py")
    directory = Path(__file__).resolve().parent
    return {"rollout_plane/" + name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in names}


def _cuda_device_fingerprints(requested):
    """Verify selected Torch UUIDs against read-only NVML inventory; no guessing.

    Matching by names or numeric ordinals alone is unsafe under visibility/order
    remapping or identical GPUs. Older Torch builds without device UUID support
    therefore fail closed. Raw UUIDs and unselected inventory never leave here.
    """
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("requested CUDA runtime unavailable")
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,name,memory.total,compute_cap,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=10)
        inventory = list(csv.reader(io.StringIO(completed.stdout), skipinitialspace=True))

        def uuid_key(value):
            value = str(value).strip().lower()
            if value.startswith("gpu-"):
                value = value[4:]
            value = value.replace("-", "")
            if not re.fullmatch("[0-9a-f]{32}", value):
                raise ValueError("unverifiable device UUID")
            return value

        by_uuid = {}
        for row in inventory:
            if len(row) != 5:
                raise ValueError("unexpected device inventory shape")
            key = uuid_key(row[0])
            if key in by_uuid:
                raise ValueError("duplicate device identity")
            by_uuid[key] = [part.strip() for part in row]
        result = {}
        for device in sorted(set(requested)):
            parsed = torch.device(device)
            index = parsed.index if parsed.index is not None else torch.cuda.current_device()
            properties = torch.cuda.get_device_properties(index)
            key = uuid_key(getattr(properties, "uuid", None))
            row = by_uuid.get(key)
            if row is None:
                raise ValueError("selected device missing from inventory")
            capability = [properties.major, properties.minor]
            if row[1] != properties.name or row[3] != f"{capability[0]}.{capability[1]}":
                raise ValueError("device properties disagree with inventory")
            memory_mib = float(row[2])
            if not math.isfinite(memory_mib) or memory_mib <= 0 or not row[4]:
                raise ValueError("incomplete device inventory")
            result[device] = {
                "uuid_sha256": hashlib.sha256(("gpu-identity-v2:" + key).encode()).hexdigest(),
                "name": properties.name, "total_memory_bytes": properties.total_memory,
                "nvml_total_memory_mib": memory_mib, "compute_capability": capability,
                "driver": row[4], "logical_ordinal": index,
            }
        return result
    except Exception:
        # Underlying subprocess/device exceptions can contain host paths or raw
        # inventory. Preserve no such details in user-facing runtime evidence.
        raise RuntimeError("requested CUDA runtime/device identity could not be verified") from None


def _runtime_fingerprint(learner_device, rollout_devices):
    """Installed/runtime identity without CUDA calls for a CPU-only execution."""
    versions = {}
    for name in ("torch", "numpy", "transformers", "peft"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    requested = [str(device) for device in (learner_device, *rollout_devices)]
    cuda = []
    for device in requested:
        parsed = torch.device(device)
        if parsed.type not in ("cpu", "cuda"):
            raise ValueError("only verified CPU and CUDA devices are supported")
        if parsed.type == "cuda":
            cuda.append(device)
    devices = _cuda_device_fingerprints(cuda) if cuda else {}
    return {
        "python": platform.python_version(), "python_implementation": platform.python_implementation(),
        "packages": versions, "torch_runtime": str(torch.__version__),
        "torch_cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if cuda else None,
        "cpu_platform": {"system": platform.system(), "machine": platform.machine(),
                         "processor": platform.processor()},
        "cuda_devices": devices,
    }


def _configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _atomic_save(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_json(value, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def tensor_bytes_sha256(state):
    """Stable hash of sorted names, shapes, dtypes and actual parameter bytes."""
    result = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().contiguous().cpu()
        result.update(canonical([name, str(value.dtype), list(value.shape)]).encode())
        result.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def _worker(db, checkpoint, run_id, policy_id, seed, backend, device,
            capacity, lease_seconds, connection, worker_index, delays, origin, segment_id):
    # Each owned worker has a process group so parent cleanup includes any
    # descendants created by a model backend. No server/network is started here.
    if hasattr(os, "setsid"):
        os.setsid()
        connection.send({"kind": "isolated", "worker": worker_index,
                         "offset_s": time.monotonic() - origin})
    _configure()
    from .text_policy_v2 import make_policy
    model = make_policy(backend, seed, device=device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    weights_hash = model.policy_hash()
    if policy_id.split(":", 1)[1] != weights_hash:
        raise RuntimeError("worker checkpoint policy mismatch")
    connection.send({"kind": "ready", "worker": worker_index,
                     "policy_id": policy_id, "offset_s": time.monotonic() - origin})
    with Store(db, capacity=capacity, lease_seconds=lease_seconds) as store:
        while True:
            lease = store.claim(f"rollout-{worker_index}", run_id, policy_id)
            if lease is None:
                outstanding = store.db.execute(
                    "SELECT COUNT(*) FROM samples WHERE run_id=? AND policy_id=? AND state IN ('queued','leased')",
                    (run_id, policy_id)).fetchone()[0]
                if not outstanding:
                    break
                time.sleep(.005)
                continue
            request = lease.request
            started = time.monotonic() - origin
            delay = delays.get(str(request["ordinal"]), 0)
            if delay:
                time.sleep(delay)
            generation_start = time.monotonic() - origin
            payload = model.sample(request["prompt"], request["max_new_tokens"], request["seed"])
            model.validate_sample(request["prompt"], payload, request["max_new_tokens"])
            if not payload["token_ids"] or len(payload["token_ids"]) > request["max_new_tokens"]:
                raise RuntimeError("sampler violated nonempty bounded token contract")
            payload.update(policy_hash=weights_hash, task_id=request["task_id"],
                           generation_start_s=generation_start,
                           generation_end_s=time.monotonic() - origin,
                           dispatch_start_s=started, straggler_delay_s=delay,
                           generation_segment_id=segment_id, worker_index=worker_index)
            store.complete(lease, payload)
            # This handshake provides a deterministic fault boundary: complete
            # has committed, and worker cannot proceed before coordinator ack.
            connection.send({"kind": "staged", "sample_id": lease.sample_id,
                             "ordinal": request["ordinal"], "attempt": lease.attempt,
                             "worker": worker_index,
                             "offset_s": time.monotonic() - origin})
            if connection.recv() != "ack":
                raise RuntimeError("invalid coordinator acknowledgement")
    connection.send({"kind": "drained", "worker": worker_index,
                     "offset_s": time.monotonic() - origin})
    connection.close()


class _Workers:
    def __init__(self, store, db, checkpoint, out, run_id, policy_id, seed,
                 backend, devices, manifest, update, fault, origin, segment_id):
        self.store, self.db, self.checkpoint, self.out = store, db, checkpoint, out
        self.run_id, self.policy_id, self.seed = run_id, policy_id, seed
        self.backend, self.devices, self.cfg = backend, devices, manifest
        self.update, self.fault, self.origin = update, fault, origin
        self.segment_id = segment_id
        self.context = mp.get_context("spawn")
        self.active = {}
        self.restarts = 0
        self.faults = 0
        self.events = []
        self.ready = set()
        self.deadline = time.monotonic() + manifest["timeout_seconds"]
        self.delays = {str(row["ordinal"]): row["delay_s"] for row in manifest.get("stragglers", [])
                       if row["update"] == update}
        self.fault_marker = out / "worker-fault.json"

    def event(self, record):
        record = {"update": self.update, "segment_id": self.segment_id, **record}
        self.events.append(record)
        with (self.out / "worker-events.jsonl").open("a") as stream:
            stream.write(canonical(record) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def start(self, index):
        parent, child = self.context.Pipe()
        process = self.context.Process(target=_worker,
            args=(self.db, str(self.checkpoint), self.run_id, self.policy_id,
                  self.seed, self.backend, self.devices[index], self.cfg["queue_capacity"],
                  self.cfg["lease_seconds"], child, index, self.delays, self.origin, self.segment_id))
        process.start()
        child.close()
        self.active[index] = {"process": process, "connection": parent,
                              "eof": False, "isolated": False}
        self.event({"kind": "spawned", "worker": index,
                    "offset_s": time.monotonic() - self.origin})

    @staticmethod
    def _signal(process, signum, isolated=False):
        if isolated and hasattr(os, "killpg"):
            # The worker proved setsid through its private pipe before backend
            # loading. Its descendants remain ours even if the leader exited.
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                pass
            return
        if not process.is_alive():
            return
        # setsid executes in worker before it sends ready. Before that boundary
        # avoid signalling a process group that may still belong to the caller.
        try:
            if hasattr(os, "getpgid") and os.getpgid(process.pid) == process.pid:
                os.killpg(process.pid, signum)
            else:
                os.kill(process.pid, signum)
        except ProcessLookupError:
            pass

    def start_all(self):
        for index in range(len(self.devices)):
            self.start(index)

    def pump(self):
        if time.monotonic() > self.deadline:
            raise TimeoutError("rollout window exceeded bounded timeout")
        for index, worker in list(self.active.items()):
            process, connection = worker["process"], worker["connection"]
            while not worker["eof"] and connection.poll():
                try:
                    message = connection.recv()
                except EOFError:
                    worker["eof"] = True
                    break
                self.event(message)
                if message["kind"] == "isolated":
                    worker["isolated"] = True
                if message["kind"] == "ready":
                    self.ready.add(index)
                    worker["isolated"] = hasattr(os, "setsid")
                if message["kind"] == "staged":
                    should_kill = (self.fault and self.fault["update"] == self.update
                                   and self.fault["ordinal"] == message["ordinal"]
                                   and not self.fault_marker.exists())
                    if should_kill:
                        record = {"update": self.update, "ordinal": message["ordinal"],
                                  "sample_id": message["sample_id"],
                                  "boundary": "durable_complete_before_ack", "segment_id": self.segment_id}
                        # Parent marker and staged event are fsynced before kill.
                        _atomic_json(record, self.fault_marker)
                        self._signal(process, signal.SIGKILL, worker["isolated"])
                        process.join(timeout=2)
                        if process.is_alive() or process.exitcode != -signal.SIGKILL:
                            raise RuntimeError("owned rollout fault did not reach SIGKILL boundary")
                        self.faults += 1
                        self.event({"kind": "killed_after_stage", **record,
                                    "worker": index, "exitcode": process.exitcode,
                                    "offset_s": time.monotonic() - self.origin})
                        break
                    try:
                        connection.send("ack")
                    except (BrokenPipeError, EOFError, ConnectionResetError):
                        # A worker can die after staging but before receiving
                        # its ack. Keep its durable completion and let normal
                        # process supervision restart the failed worker.
                        worker["eof"] = True
                        break
            if not process.is_alive():
                process.join(timeout=0)
                exitcode = process.exitcode
                # Reap any owned group descendants before dropping the only
                # durable-in-memory association with this exited leader.
                self._signal(process, signal.SIGKILL, worker["isolated"])
                connection.close()
                del self.active[index]
                if exitcode:
                    if self.restarts >= self.cfg["max_worker_restarts"]:
                        raise RuntimeError("bounded rollout worker restart budget exhausted")
                    self.restarts += 1
                    self.event({"kind": "restarted", "worker": index, "exitcode": exitcode,
                                "offset_s": time.monotonic() - self.origin})
                    self.start(index)

    def wait(self, predicate):
        began = time.monotonic()
        while True:
            self.pump()
            if predicate():
                return time.monotonic() - began
            if not self.active:
                raise RuntimeError("workers exited before durable batch completion")
            time.sleep(.002)

    def join(self):
        while self.active:
            self.pump()
            if self.active:
                time.sleep(.002)

    def close(self):
        for worker in self.active.values():
            self._signal(worker["process"], signal.SIGTERM, worker["isolated"])
        for worker in self.active.values():
            process = worker["process"]
            process.join(timeout=2)
            # Also kill descendants after a leader has already exited.
            self._signal(process, signal.SIGKILL, worker["isolated"])
            if process.is_alive():
                process.join(timeout=2)
            worker["connection"].close()
        self.active.clear()


def _evaluation(model, manifest):
    rows = []
    for ordinal, task in enumerate(manifest["taskset"]["evaluation"]):
        payload = model.sample(task["prompt"], manifest["evaluation_max_new_tokens"],
                               manifest["evaluation_seed"] + ordinal)
        rows.append({"task_id": task["task_id"], "text": payload["text"],
                     "token_ids": payload["token_ids"], "stop_reason": payload["stop_reason"],
                     **evaluate(task, payload["text"])})
    return {"reward": sum(row["reward"] for row in rows) / len(rows) if rows else None,
            "valid_format_fraction": sum(row["valid_format"] for row in rows) / len(rows) if rows else None,
            "tasks": len(rows), "rows": rows}


def _validate(manifest, arm, devices, seed, scenario):
    validate_taskset(manifest["taskset"])
    if manifest["schema"] != 2 or arm not in ("sync", "overlap"):
        raise ValueError("schema 2 and sync/overlap arm required")
    if seed not in manifest["seeds"] or scenario not in manifest["scenarios"]:
        raise ValueError("seed/scenario outside frozen manifest")
    if len(devices) != manifest["worker_count"] or not devices:
        raise ValueError("rollout devices must match frozen worker_count")
    if manifest["queue_capacity"] < manifest["samples_per_update"]:
        raise ValueError("sync barrier requires bounded capacity >= samples_per_update")
    for key in ("samples_per_update", "updates", "lease_seconds", "timeout_seconds", "gradient_clip", "learning_rate"):
        if not math.isfinite(manifest[key]) or manifest[key] <= 0:
            raise ValueError("positive workload bounds required")
    if type(manifest["max_worker_restarts"]) is not int or manifest["max_worker_restarts"] < 0:
        raise ValueError("nonnegative bounded worker restart budget required")
    if not manifest["token_caps"] or any(type(x) is not int or not 1 <= x <= 256 for x in manifest["token_caps"]):
        raise ValueError("positive token caps required")
    if not manifest["taskset"]["train"]:
        raise ValueError("training taskset must be nonempty")
    tasks = manifest["taskset"]["train"] + manifest["taskset"]["evaluation"]
    if len({task["task_id"] for task in tasks}) != len(tasks):
        raise ValueError("task IDs must be unique across train/evaluation")


def run(manifest, output, arm, backend="tiny", learner_device="cpu",
        rollout_devices=("cpu", "cpu"), resume=False, seed=17, scenario="clean"):
    """Run or resume frozen windows; returns portable result and writes evidence.

    ``manifest`` is a dict or JSON path. Resume identity includes hardware/arm;
    logical sample identity excludes arm so paired runs retain identical IDs.
    Injected learner failure raises LearnerRestartRequired after worker cleanup;
    the CLI turns that boundary into a real death of its owned learner process.
    """
    began_run = time.monotonic()
    segment_id = uuid.uuid4().hex
    _configure()
    from .text_policy_v2 import make_policy
    if not isinstance(manifest, dict):
        manifest = json.loads(Path(manifest).read_text())
    devices = tuple(rollout_devices.split(",") if isinstance(rollout_devices, str) else rollout_devices)
    _validate(manifest, arm, devices, seed, scenario)
    output = Path(output)
    identity = {"manifest": manifest, "backend": backend, "seed": seed, "scenario": scenario}
    logical_id = "v2-" + _digest(identity)
    execution = {"logical_id": logical_id, "arm": arm,
                 "learner_device": learner_device, "rollout_devices": list(devices),
                 "source_sha256": _source_hashes(),
                 "runtime_fingerprint": _runtime_fingerprint(learner_device, devices)}
    if output.exists() and not resume:
        raise ValueError("output exists; use a fresh output directory or --resume")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "run.json"
    if resume:
        if json.loads(manifest_path.read_text()) != {"identity": identity, "execution": execution}:
            raise ValueError("resume manifest/execution identity mismatch")
    else:
        _atomic_json({"identity": identity, "execution": execution}, manifest_path)
    checkpoint = output / "checkpoint.pt"
    model_load_start = time.monotonic()
    model = make_policy(backend, seed, device=learner_device)
    model.eval()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=manifest["learning_rate"])
    if resume:
        state = torch.load(checkpoint, map_location=learner_device, weights_only=False)
        if state["logical_id"] != logical_id or state["execution_sha256"] != _digest(execution):
            raise ValueError("checkpoint identity mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        # Measurement sidecars are written after the authoritative checkpoint
        # so measured window_s can include its fsync/rename cost.
        for index, row in enumerate(state["history"]):
            sidecar = output / f"window-{row['update']:04d}.json"
            if sidecar.exists():
                recorded = json.loads(sidecar.read_text())
                if recorded["consumed_sample_ids"] != row["consumed_sample_ids"] or recorded["parameter_bytes_sha256"] != row["parameter_bytes_sha256"]:
                    raise ValueError("checkpoint measurement sidecar mismatch")
                state["history"][index] = recorded
        model_load_s = time.monotonic() - model_load_start
        initial_eval_s_this_segment = 0.0
    else:
        model_load_s = time.monotonic() - model_load_start
        initial_eval_start = time.monotonic()
        initial_eval = _evaluation(model, manifest)
        initial_eval_s_this_segment = time.monotonic() - initial_eval_start
        state = {"logical_id": logical_id, "execution_sha256": _digest(execution), "next_update": 0, "history": [],
                 "initial_eval": initial_eval, "initial_eval_s": initial_eval_s_this_segment}
        _atomic_save({**state, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint)
    training_start = time.monotonic()
    segment_first_update = state["next_update"]
    _atomic_json({"segment_id": segment_id, "resumed": resume,
                  "first_update": segment_first_update, "model_load_s": model_load_s,
                  "initial_eval_s_this_segment": initial_eval_s_this_segment,
                  "source_sha256": execution["source_sha256"]},
                 output / f"segment-{segment_id}.json")
    scenario_config = manifest["scenarios"][scenario]
    db = str(output / "rollouts.sqlite")
    with Store(db, capacity=manifest["queue_capacity"], lease_seconds=manifest["lease_seconds"]) as store:
        store.register_run(logical_id, identity)
        for update in range(state["next_update"], manifest["updates"]):
            began_window = time.monotonic()
            weights_hash = model.policy_hash()
            policy_id = f"{update}:{weights_hash}"
            store.register_policy(logical_id, policy_id, {"update": update, "policy_hash": weights_hash})
            sample_ids, task_lookup = [], {}
            for ordinal in range(manifest["samples_per_update"]):
                task = manifest["taskset"]["train"][(update * manifest["samples_per_update"] + ordinal) % len(manifest["taskset"]["train"])]
                request = {"task_id": task["task_id"], "prompt": task["prompt"], "ordinal": ordinal,
                           "max_new_tokens": manifest["token_caps"][ordinal % len(manifest["token_caps"])],
                           "seed": seed * 100000 + update * manifest["samples_per_update"] + ordinal}
                sid = store.enqueue(logical_id, policy_id, f"{update:08d}:{ordinal:08d}", request)
                sample_ids.append(sid)
                task_lookup[sid] = task
            optimizer.zero_grad(set_to_none=True)
            waiting = backward = 0.0
            max_error = 0.0
            samples = []
            supervisor = _Workers(store, db, checkpoint, output, logical_id, policy_id,
                                  seed, backend, devices, manifest, update,
                                  scenario_config.get("worker_after_stage"), began_run, segment_id)
            try:
                supervisor.start_all()
                def staged(sid):
                    return store.get(sid)["state"] in ("completed", "accepted")
                if arm == "sync":
                    waiting += supervisor.wait(lambda: all(staged(sid) for sid in sample_ids))
                for ordinal, sid in enumerate(sample_ids):
                    waiting += supervisor.wait(lambda sid=sid: staged(sid))
                    record = store.get(sid)
                    payload = record["payload"]
                    if payload["policy_hash"] != weights_hash or record["policy_id"] != policy_id:
                        raise RuntimeError("exact-policy admission rejected rollout evidence")
                    if payload["task_id"] != record["request"]["task_id"]:
                        raise RuntimeError("rollout task identity rejected")
                    model.validate_sample(record["request"]["prompt"], payload, record["request"]["max_new_tokens"])
                    began_backward = time.monotonic()
                    scores = model.score(record["request"]["prompt"], payload["token_ids"])
                    behavior = torch.tensor(payload["behavior_logprobs"], device=scores.device, dtype=scores.dtype)
                    if scores.shape != behavior.shape or not torch.isfinite(scores).all():
                        raise RuntimeError("invalid learner score evidence")
                    error = float((scores.detach().float() - behavior.float()).abs().max())
                    max_error = max(max_error, error)
                    if error > manifest["behavior_logprob_atol"]:
                        raise RuntimeError("behavior logprob parity rejected")
                    reward = evaluate(task_lookup[sid], payload["text"])
                    loss = -float(reward["reward"]) * scores.sum() / len(sample_ids)
                    loss.backward()
                    if scores.is_cuda:
                        torch.cuda.synchronize(scores.device)
                    backward_end = time.monotonic()
                    backward += backward_end - began_backward
                    newly_accepted = store.accept(sid, logical_id, policy_id)
                    row = {"sample_id": sid, "sample_key": record["sample_key"], "ordinal": ordinal,
                           "task_id": payload["task_id"], "policy_id": policy_id,
                           "token_ids": payload["token_ids"], "behavior_logprobs": payload["behavior_logprobs"],
                           "text": payload["text"], "stop_reason": payload["stop_reason"],
                           "max_new_tokens": record["request"]["max_new_tokens"],
                           "generation_start_s": payload["generation_start_s"],
                           "generation_end_s": payload["generation_end_s"],
                           "generation_segment_id": payload["generation_segment_id"],
                           "backward_segment_id": segment_id,
                           "straggler_delay_s": payload["straggler_delay_s"],
                           "worker_index": payload["worker_index"],
                           "backward_start_s": began_backward - began_run,
                           "backward_end_s": backward_end - began_run,
                           "behavior_logprob_max_abs_error": error,
                           "attempt": record["attempt"], "newly_accepted_this_segment": newly_accepted,
                           "version_lag": 0, **reward}
                    samples.append(row)
                    fault = scenario_config.get("learner_after_accept")
                    marker = output / "learner-fault.json"
                    if fault and fault["update"] == update and fault["ordinal"] == ordinal and not marker.exists():
                        _atomic_json({"update": update, "ordinal": ordinal, "sample_id": sid,
                                      "boundary": "backward_and_accept_before_checkpoint", "segment_id": segment_id}, marker)
                        # Preserve the requested partial-gradient/acceptance
                        # boundary while draining owned in-flight work to disk.
                        # This fault tests learner replay, not a second worker
                        # failure with a potentially long lease deadline.
                        supervisor.join()
                        raise LearnerRestartRequired("injected learner restart; resume from previous barrier checkpoint")
                supervisor.join()
                if model.policy_hash() != weights_hash:
                    raise RuntimeError("learner weights changed before optimizer barrier")
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise RuntimeError("nonfinite gradients")
                torch.nn.utils.clip_grad_norm_(model.parameters(), manifest["gradient_clip"])
                optimizer.step()
                if learner_device.startswith("cuda"):
                    torch.cuda.synchronize()
                elapsed = time.monotonic() - began_window
                accepted_tokens = sum(len(s["token_ids"]) for s in samples)
                summary = {"update": update, "segment_id": segment_id, "policy_id": policy_id, "next_policy_hash": model.policy_hash(),
                           "consumed_sample_ids": sample_ids, "samples": samples,
                           "accepted_tokens": accepted_tokens, "samples_per_update": len(samples),
                           "reward": sum(s["reward"] for s in samples) / len(samples),
                           "valid_format_fraction": sum(s["valid_format"] for s in samples) / len(samples),
                           "window_s": elapsed, "learner_sample_wait_s": waiting, "backward_s": backward,
                           "window_tokens_per_s": accepted_tokens / elapsed,
                           "behavior_logprob_max_abs_error": max_error, "version_lag": 0, "drops": 0,
                           "worker_restarts": supervisor.restarts, "worker_faults_injected": supervisor.faults,
                           "worker_events": supervisor.events,
                           "parameter_bytes_sha256": tensor_bytes_sha256(model.state_dict())}
                state["history"].append(summary)
                state["next_update"] = update + 1
                checkpoint_start = time.monotonic()
                _atomic_save({**state, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, checkpoint)
                summary["checkpoint_s"] = time.monotonic() - checkpoint_start
                summary["window_s"] = time.monotonic() - began_window
                summary["window_tokens_per_s"] = accepted_tokens / summary["window_s"]
                _atomic_json(summary, output / f"window-{update:04d}.json")
            finally:
                supervisor.close()
        acceptance_events = [event for event in store.events() if event["kind"] == "accepted"]
        if len(acceptance_events) != len({event["sample_id"] for event in acceptance_events}):
            raise RuntimeError("duplicate durable acceptance")
        durable_accepted_samples = len(acceptance_events)
    training_wall = time.monotonic() - training_start
    final_eval_start = time.monotonic()
    final_eval = _evaluation(model, manifest)
    final_eval_s = time.monotonic() - final_eval_start
    segment_history = state["history"][segment_first_update:]
    result = {"schema": 2, "logical_id": logical_id, "manifest_sha256": _digest(manifest),
              "seed": seed, "scenario": scenario, "arm": arm, "backend": backend,
              "segment_id": segment_id, "source_sha256": execution["source_sha256"],
              "runtime_fingerprint": execution["runtime_fingerprint"],
              "model_load_s": model_load_s, "initial_eval_s": state["initial_eval_s"],
              "initial_eval_s_this_segment": initial_eval_s_this_segment, "final_eval_s": final_eval_s,
              "execution": execution, "initial_eval": state["initial_eval"], "final_eval": final_eval,
              "history": state["history"], "final_policy_hash": model.policy_hash(),
              "final_parameter_bytes_sha256": tensor_bytes_sha256(model.state_dict()),
              "durable_accepted_samples": durable_accepted_samples,
              "accepted_tokens": sum(row["accepted_tokens"] for row in state["history"]),
              "training_wall_s_this_segment": training_wall,
              "accepted_tokens_per_training_s_this_segment": sum(row["accepted_tokens"] for row in segment_history) / training_wall,
              "run_wall_s_this_segment": time.monotonic() - began_run,
              "segment_first_update": segment_first_update, "resumed": resume,
              "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                          "threads_per_process": 1, "worker_count": len(devices),
                          "parameters": sum(p.numel() for p in model.parameters()),
                          "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad)},
              "measurement_notes": ["CPU multi-process measurements include worker startup and checkpoint loading.",
                  "Straggler delays are injected from immutable job IDs and are separately recorded.",
                  "Resume throughput covers this invocation only; interrupted work is not a clean comparison.",
                  "Generation/backward offsets are comparable only when their segment IDs match.",
                  "initial_eval_s is persisted from initialization; initial_eval_s_this_segment is zero on resume.",
                  "Canonical ordinal backward order is identical across arms; all optimizer steps follow a full exact-policy barrier."]}
    _atomic_json(result, output / "result.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--arm", choices=("sync", "overlap"), default="sync")
    parser.add_argument("--backend", choices=("tiny", "hf"), default="tiny")
    parser.add_argument("--learner-device", default="cpu")
    parser.add_argument("--rollout-devices", default="cpu,cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--scenario", default="clean")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    def interrupt_for_cleanup(signum, frame):
        raise KeyboardInterrupt

    previous_sigterm = signal.signal(signal.SIGTERM, interrupt_for_cleanup)
    try:
        try:
            result = run(args.manifest, args.output, args.arm, args.backend,
                         args.learner_device, args.rollout_devices, args.resume, args.seed, args.scenario)
        except LearnerRestartRequired:
            # All owned workers were cleaned in run's finally before learner death.
            os.kill(os.getpid(), signal.SIGKILL)
            raise
        except KeyboardInterrupt:
            # SIGTERM and Ctrl-C both unwind run's owned-worker finally blocks.
            raise SystemExit(130) from None
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
    print(canonical({"final_parameter_bytes_sha256": result["final_parameter_bytes_sha256"],
                     "accepted_tokens": result["accepted_tokens"], "final_eval": result["final_eval"]}))


if __name__ == "__main__":
    main()

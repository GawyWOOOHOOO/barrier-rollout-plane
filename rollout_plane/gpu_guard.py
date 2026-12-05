"""Run an owned process group on explicitly selected, presently idle GPUs.

Advisory locks coordinate this project's runs only. They cannot reserve devices
against other lab users; respect the lab's allocation policy before invoking.
"""
import argparse
import csv
import fcntl
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def snapshot(indices):
    text = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True)
    rows = []
    for row in csv.reader(io.StringIO(text)):
        if int(row[0]) in indices:
            rows.append({"index": int(row[0]), "name": row[1].strip(),
                         "memory_mib": int(row[2]), "utilization_pct": int(row[3])})
    if len(rows) != len(indices):
        raise RuntimeError("requested device unavailable")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", required=True, help="physical GPU indices, comma separated")
    p.add_argument("--telemetry", required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    indices = [int(x) for x in args.gpus.split(",")]
    if len(set(indices)) != len(indices) or not args.command:
        p.error("distinct GPUs and command required")
    command = args.command[1:] if args.command[0] == "--" else args.command
    locks = []
    for index in sorted(indices):
        stream = open(f"/tmp/rollout-plane-{os.getuid()}-gpu-{index}.lock", "a")
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(stream)
    # NVML utilization can retain the preceding process's sampling window after
    # its CUDA context exits. Require observed idleness; allow bounded settling.
    deadline = time.monotonic() + 10
    while True:
        initial = snapshot(indices)
        if all(r["memory_mib"] <= 128 and r["utilization_pct"] == 0 for r in initial):
            break
        if time.monotonic() >= deadline:
            raise RuntimeError("selected GPU is not idle; no process started")
        time.sleep(0.5)
    path = Path(args.telemetry)
    path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus, CUBLAS_WORKSPACE_CONFIG=":4096:8",
               OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    started = time.monotonic()
    proc = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        with path.open("x") as log:
            while True:
                log.write(json.dumps({"offset_s": time.monotonic() - started,
                                      "devices": snapshot(indices)}) + "\n")
                log.flush()
                if proc.poll() is not None:
                    break
                time.sleep(0.5)
        if proc.returncode:
            raise SystemExit(proc.returncode)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        for stream in locks:
            stream.close()


if __name__ == "__main__":
    main()

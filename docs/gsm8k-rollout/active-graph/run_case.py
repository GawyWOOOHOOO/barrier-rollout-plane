"""Run one frozen arm with the prior train-only grader."""
import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

from grader import evaluate
from rollout_plane import long_window
from scripts import decode_study

MANIFEST = Path(__file__).with_name("runtime-manifest.json")
FROZEN_SHA256 = "64a511caa78f3968f2ce416074a322c1b7e686aa98b8d2f4baebc9891d66b49a"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(149, 151, 157), required=True)
    parser.add_argument("--arm", choices=("static", "graph"), required=True)
    args = parser.parse_args()
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != FROZEN_SHA256:
        parser.error("manifest differs from the frozen workload")
    with patch.object(long_window, "evaluate", evaluate), patch.object(decode_study, "evaluate", evaluate):
        decode_study.train(args.model_dir, args.out, MANIFEST, args.seed, args.arm, "cuda:0")


if __name__ == "__main__":
    main()

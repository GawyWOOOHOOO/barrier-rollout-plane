"""Run the frozen train-only format pilot with the existing exact-policy learner."""
import argparse
from pathlib import Path
from unittest.mock import patch

from freeze import verified_bytes
from grader import evaluate

MANIFEST_SHA = "04d8bbfe87ced7e3b7601c60cab8f2ea52803b0bca561562ffdaeb4bcd254041"


def train(model_dir, out, device):
    manifest = Path(__file__).with_name("manifest.json")
    verified_bytes(manifest, MANIFEST_SHA)

    from rollout_plane import long_window
    from scripts import decode_study

    # Both modules hold references imported from long_tasks. Install the pilot grader
    # only inside this process, for both optimizer rewards and the diagnostic batch.
    with patch.object(long_window, "evaluate", evaluate), patch.object(decode_study, "evaluate", evaluate):
        decode_study.train(model_dir, out, manifest, 131, "dynamic", device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    train(args.model_dir, args.out, "cuda:0")


if __name__ == "__main__":
    main()

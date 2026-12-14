"""Create a single predeclared development manifest from pinned GSM8K JSONL."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from grader import MODE

ORIGINAL_SHA = "785e241ff49dc595a8286b0494447be47660ac61240819590dc54d343f9f6c59"
SOURCE_SHA = {
    "train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
PROMPT = (
    "Solve the math problem. Show your work briefly. "
    "On the last line write Final answer: followed by just the numeric answer on that same line. "
    "Do not add units, brackets, or LaTeX.\n\n"
)


def verified_bytes(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"unexpected input bytes for {path.name}")
    return raw


def question_key(question):
    return " ".join(question.casefold().split())


def select(train, test, original):
    excluded_ids = set()
    excluded_questions = {question_key(row["question"]) for row in test}
    for group in ("train", "smoke", "eval"):
        for task in original[group]:
            excluded_ids.add(task["task_id"])
            excluded_questions.add(question_key(task["prompt"].split("\n\n", 1)[1]))

    ranked = []
    for index, row in enumerate(train):
        task_id = f"gsm8k-train-{index}"
        question = row["question"]
        if task_id in excluded_ids or question_key(question) in excluded_questions:
            continue
        rank = hashlib.sha256(f"{MODE}:train:{index}:{question}".encode()).hexdigest()
        ranked.append((rank, task_id, row))

    selected = []
    for rank, task_id, row in sorted(ranked):
        key = question_key(row["question"])
        if key in excluded_questions:
            continue
        excluded_questions.add(key)
        answer = row["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        if not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", answer):
            raise ValueError(f"non-numeric official answer on {task_id}")
        selected.append({
            "task_id": task_id, "rank_sha256": rank,
            "prompt": PROMPT + row["question"], "answer": answer,
        })
        if len(selected) == 32:
            return selected[:24], selected[24:]
    raise ValueError("fewer than 32 fresh train questions")


def freeze(source_dir, original_path):
    original = json.loads(verified_bytes(original_path, ORIGINAL_SHA))
    sources = {
        split: [json.loads(line) for line in verified_bytes(
            source_dir / f"{split}.jsonl", digest).splitlines()]
        for split, digest in SOURCE_SHA.items()
    }
    train, diagnostic = select(sources["train"], sources["test"], original)
    settings = {key: original[key] for key in (
        "schema", "model", "model_revision", "temperature", "cap", "jobs_per_update",
        "learning_rate", "gradient_clip", "replay_atol", "width", "cache_capacity", "warmup", "timed",
    )}
    return {
        **settings, "reward_mode": MODE, "seeds": [131], "arm_order": {"131": ["dynamic"]},
        "train": train, "smoke": [], "eval": diagnostic, "eval_role": "train-only diagnostic",
        "dataset": original["dataset"],
        "excluded_manifest_sha256": ORIGINAL_SHA,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = freeze(args.source_dir, args.original)
    with args.out.open("x") as output:
        json.dump(manifest, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()

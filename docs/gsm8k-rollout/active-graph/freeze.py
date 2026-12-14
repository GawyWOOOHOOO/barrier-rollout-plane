"""Freeze disjoint GSM8K train and official test rows for the active graph study."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

SALT = "gsm8k-active-graph-v1"
MODE = "gsm8k-format-pilot-v1"
PROMPT = (
    "Solve the math problem. Show your work briefly. "
    "On the last line write Final answer: followed by just the numeric answer on that same line. "
    "Do not add units, brackets, or LaTeX.\n\n"
)

PRIOR_SHA = {
    "original": "785e241ff49dc595a8286b0494447be47660ac61240819590dc54d343f9f6c59",
    "pilot": "04d8bbfe87ced7e3b7601c60cab8f2ea52803b0bca561562ffdaeb4bcd254041",
}
SOURCE_SHA = {
    "train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
TRAIN_SETTINGS = (
    "schema", "model", "model_revision", "temperature", "cap", "jobs_per_update",
    "learning_rate", "gradient_clip", "replay_atol", "width", "cache_capacity",
    "warmup", "timed",
)
ARM_ORDER = {"149": ["static", "graph"], "151": ["graph", "static"], "157": ["static", "graph"]}


def verified_bytes(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"unexpected input bytes for {path.name}")
    return raw


def question_key(question):
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def select(split, rows, count, excluded_ids, excluded_questions):
    ranked = []
    for index, row in enumerate(rows):
        task_id = f"gsm8k-{split}-{index}"
        question = row["question"]
        key = question_key(question)
        if task_id in excluded_ids or key in excluded_questions:
            continue
        rank = hashlib.sha256(f"{SALT}:{split}:{index}:{question}".encode()).hexdigest()
        ranked.append((rank, index, task_id, key, row))

    selected = []
    for rank, index, task_id, key, row in sorted(ranked):
        if key in excluded_questions:
            continue
        excluded_questions.add(key)
        answer = row["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        if not re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", answer):
            raise ValueError(f"non-numeric official answer on {task_id}")
        selected.append({
            "task_id": task_id,
            "source_split": split,
            "source_row_range": [index, index + 1],
            "rank_sha256": rank,
            "prompt": PROMPT + row["question"],
            "answer": answer,
        })
        if len(selected) == count:
            return selected
    raise ValueError(f"fewer than {count} fresh {split} questions")


def freeze(source_dir, original_path, pilot_path):
    original = json.loads(verified_bytes(original_path, PRIOR_SHA["original"]))
    pilot = json.loads(verified_bytes(pilot_path, PRIOR_SHA["pilot"]))
    sources = {
        split: [json.loads(line) for line in verified_bytes(
            source_dir / f"{split}.jsonl", digest).splitlines()]
        for split, digest in SOURCE_SHA.items()
    }

    question_keys = {
        split: {question_key(row["question"]) for row in rows}
        for split, rows in sources.items()
    }
    excluded_questions = question_keys["train"] & question_keys["test"]
    excluded_ids = set()
    for prior in (original, pilot):
        for group in ("train", "smoke", "eval"):
            for task in prior[group]:
                excluded_ids.add(task["task_id"])
                excluded_questions.add(question_key(task["prompt"].split("\n\n", 1)[1]))

    train = select("train", sources["train"], 24, excluded_ids, excluded_questions)
    heldout = select("test", sources["test"], 8, excluded_ids, excluded_questions)
    return {
        **{key: pilot[key] for key in TRAIN_SETTINGS},
        "selection_salt": SALT,
        "reward_mode": MODE,
        "seeds": [int(seed) for seed in ARM_ORDER],
        "arm_order": ARM_ORDER,
        "train": train,
        "smoke": [],
        "eval": heldout,
        "eval_role": "official-test diagnostic excluded from training updates",
        "dataset": original["dataset"],
        "excluded_manifest_sha256": PRIOR_SHA,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = freeze(args.source_dir, args.original, args.pilot)
    with args.out.open("x") as output:
        json.dump(manifest, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()

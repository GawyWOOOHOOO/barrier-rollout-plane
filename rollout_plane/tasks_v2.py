"""Small generated arithmetic tasks and deterministic graders.

These are auditable arithmetic fixtures, not a standard reasoning benchmark.
Answers are coordinator-side labels and must not enter rollout job payloads.
"""
from __future__ import annotations

import hashlib
import json
import re


PROMPT_SUFFIX = "\nPut your result on the final line as: Final answer: INTEGER"
SUM_EXAMPLES = ((1, 2), (3, 3), (2, 4))
SUM_PREFIX = "Complete each arithmetic sum.\n1 + 2 = 3\n3 + 3 = 6\n2 + 4 = 6\n"
INTEGER = re.compile(r"([+-]?[0-9]{1,10})\Z")
FINAL = re.compile(r"Final answer: ([+-]?[0-9]{1,10})\Z")


def make_task(family: str, a: int, b: int, c: int, split: str) -> dict:
    if split not in ("train", "evaluation"):
        raise ValueError("unknown split")
    if any(type(x) is not int or not 1 <= x <= 99 for x in (a, b, c)):
        raise ValueError("positive small integer operands required")
    if family == "inventory":
        prompt = (f"Mina has {a} marbles. She receives {b} bags with {c} marbles "
                  f"in each bag, then gives away {c + 1} marbles. How many remain?")
        answer = a + b * c - (c + 1)
    elif family == "perimeter":
        prompt = (f"A rectangle is {a} meters long and {b} meters wide. "
                  f"A rope follows its perimeter {c} times. How many meters of rope are needed?")
        answer = 2 * (a + b) * c
    elif family == "tickets":
        paid = a * b + c
        prompt = (f"Each ticket costs {a} dollars. Arun buys {b} tickets and pays "
                  f"{paid} dollars. How many dollars of change should he receive?")
        answer = c
    elif family == "sum":
        if c != 1:
            raise ValueError("sum tasks require third operand sentinel 1")
        prompt = f"{SUM_PREFIX}{a} + {b} ="
        answer = a + b
    else:
        raise ValueError("unknown task family")
    if family != "sum":
        prompt += PROMPT_SUFFIX
    task_id = hashlib.sha256(json.dumps([family, a, b, c, split]).encode()).hexdigest()[:20]
    return {"task_id": task_id, "family": family, "operands": [a, b, c],
            "split": split, "prompt": prompt, "answer": answer}


def taskset() -> dict:
    families = ("inventory", "perimeter", "tickets")
    return {
        "train": [make_task(families[i % 3], 2 + i % 5, 3 + i % 4, 1 + i % 6, "train")
                  for i in range(8)],
        "evaluation": [make_task(families[i % 3], 11 + i, 12 + i % 3, 10 + i, "evaluation")
                       for i in range(6)],
    }


def evaluate(task: dict, text: str) -> dict:
    """Binary exact-answer reward; no execution, shaping or length normalization."""
    if not isinstance(text, str) or len(text) > 16384:
        return {"reward": 0.0, "valid_format": False, "prediction": None}
    lines = text.strip().splitlines()
    if task.get("family") == "sum":
        first = next((line.strip() for line in lines if line.strip()), "")
        match = INTEGER.fullmatch(first)
    else:
        match = FINAL.fullmatch(lines[-1].strip()) if lines else None
    prediction = int(match.group(1)) if match else None
    return {"reward": float(prediction == task["answer"]) if match else 0.0,
            "valid_format": match is not None, "prediction": prediction}


def validate_taskset(value: dict) -> None:
    ids, prompts = set(), set()
    sum_pairs = {tuple(sorted(pair)) for pair in SUM_EXAMPLES}
    for split in ("train", "evaluation"):
        if not value.get(split):
            raise ValueError("nonempty training and evaluation tasks required")
        for task in value[split]:
            expected = make_task(task["family"], *task["operands"], split)
            if task != expected or task["task_id"] in ids or task["prompt"] in prompts:
                raise ValueError("task labels, identities and split prompts must match generator")
            if task["family"] == "sum":
                pair = tuple(sorted(task["operands"][:2]))
                if pair in sum_pairs:
                    raise ValueError("sum pairs must be distinct up to commutation and disjoint from examples")
                sum_pairs.add(pair)
            ids.add(task["task_id"])
            prompts.add(task["prompt"])

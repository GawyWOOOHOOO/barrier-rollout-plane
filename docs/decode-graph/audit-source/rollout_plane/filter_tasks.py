"""Stable zero deletion with a frozen input stream and edit-distance reward."""
from __future__ import annotations

import hashlib
import re

MODE = "stable_filter"
SOURCES = {
    "pilot": {"train": (50231, 32), "evaluation": (12991, 8)},
    "heldout": {"train": (71329, 64), "evaluation": (77249, 12)},
}
EXAMPLES = (
    (0, 3, 3, 0, 7, 0, 1, 0),
    (5, 0, 6, 9, 0, 0, 4, 6, 0, 2, 0, 2, 8, 0, 3, 0),
)
RESULT = re.compile(r"Result:[ \t]*([0-9](?:[ \t]*,[ \t]*[0-9]){0,63})")


def _format(digits: tuple[int, ...]) -> str:
    return ", ".join(map(str, digits))


def _answer(digits: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(digit for digit in digits if digit != 0)


def _record(digits: tuple[int, ...]) -> dict:
    examples = [
        f"Input: {_format(example)}\nResult: {_format(_answer(example))}"
        for example in EXAMPLES
    ]
    prompt = "\n\n".join([
        "Remove every 0 from the input list. Keep every other digit in its original "
        "order, including repeated digits. Reply with one Result: line, separating "
        "digits with commas. Do not include any explanation.",
        *examples,
        f"Input: {_format(digits)}",
    ])
    identity = hashlib.sha256(b"stable-filter-v1:" + bytes(digits)).hexdigest()[:20]
    return {"task_id": identity, "prompt": prompt, "answer": list(_answer(digits)),
            "digits": list(digits)}


def frozen_tasksets() -> dict:
    """Generate deterministic, mutually disjoint inputs and answer sequences."""
    result = {}
    used_answers = {_answer(example) for example in EXAMPLES}
    for phase, splits in SOURCES.items():
        result[phase] = {}
        for split, (seed, count) in splits.items():
            result[phase][split] = rows = []
            counter = 0
            while len(rows) < count:
                stream = hashlib.sha512(f"stable-filter-v1/{seed}/{counter}".encode("ascii")).digest()
                counter += 1
                width = 16 + stream[0] % 34
                # Five symbols out of fourteen map to zero. The rest map to 1–9.
                digits = tuple(max(0, byte % 14 - 4) for byte in stream[1:1 + width])
                answer = _answer(digits)
                if len(answer) < 8 or width - len(answer) < 4 or answer in used_answers:
                    continue
                used_answers.add(answer)
                rows.append(_record(digits))
    return result


def _edit_distance(prediction: list[int], answer: list[int]) -> int:
    previous = list(range(len(answer) + 1))
    for index, digit in enumerate(prediction, start=1):
        current = [index]
        for column, expected in enumerate(answer, start=1):
            current.append(min(
                previous[column] + 1,
                current[column - 1] + 1,
                previous[column - 1] + (digit != expected),
            ))
        previous = current
    return previous[-1]


def evaluate(task: dict, text: str) -> dict:
    """Score a single result line by normalized digit edit distance.

    Insertions, deletions and substitutions are penalized equally, so dropping
    an early digit does not invalidate all later positions. The reward is one
    exactly when the answer sequence is correct. Malformed output earns zero.
    """
    match = RESULT.fullmatch(text.strip()) if isinstance(text, str) and len(text) <= 1024 else None
    if match is None:
        return {"reward": 0.0, "prediction": None, "valid_format": False}
    prediction = [int(digit) for digit in match[1].split(",")]
    answer = task["answer"]
    distance = _edit_distance(prediction, answer)
    return {
        "reward": 1.0 - distance / max(len(prediction), len(answer)),
        "prediction": prediction,
        "valid_format": True,
    }

"""Frozen ascending integer ranges, separate from the sequence development probe."""
from __future__ import annotations

import hashlib
import re

from .filter_tasks import _edit_distance

MODE = "ascending_range"
DOMAIN = "ascending-range-v1"
BATCH_WIDTH = 8
LENGTH_MIN = 14
LENGTH_MAX = 41
SPLIT_COUNTS = {
    "pilot": {"train": 32, "evaluation": 8},
    "heldout": {"train": 64, "evaluation": 12},
}
# Ordered Start/End/Step inputs from sequence-probe-dev-v1's range_one arm.
# Keep the full snapshot here so production task generation has no script dependency.
PROBE_INPUTS = (
    (20, 34, 1), (65, 33, -1), (27, -11, -1), (30, -6, -1),
    (32, 57, 1), (24, 51, 1), (37, 17, -1), (24, -16, -1),
    (34, 0, -1), (27, 58, 1), (36, 58, 1), (55, 39, -1),
    (11, 40, 1), (75, 88, 1), (8, -15, -1), (20, 2, -1),
)
CSV = re.compile(r"-?[0-9]{1,4}(?:[ \t]*,[ \t]*-?[0-9]{1,4})*")


def _stream(domain: str, counter: int) -> bytes:
    return hashlib.sha512(f"{DOMAIN}/{domain}/{counter}".encode("ascii")).digest()


def _answer(start: int, end: int, step: int) -> tuple[int, ...]:
    return tuple(range(start, end + step, step))


def _record(source: tuple[int, int, int], answer: tuple[int, ...]) -> dict:
    start, end, step = source
    return {
        "task_id": hashlib.sha256(f"{DOMAIN}/{start}/{end}/{step}".encode("ascii")).hexdigest()[:20],
        "prompt": (
            "List the integers from Start to End in the given order, including both "
            "endpoints. Add Step to get each next integer. Reply with one "
            "comma-separated list. Do not include an explanation.\n\n"
            f"Start: {start}\nEnd: {end}\nStep: {step}"
        ),
        "input": list(source),
        "answer": list(answer),
    }


def _batch_lengths(domain: str, batch: int, width: int) -> list[int]:
    """Cover eight length strata and fix row order independently of length."""
    span = LENGTH_MAX - LENGTH_MIN + 1
    offsets = _stream(f"{domain}/length-offsets", 0)
    lengths = []
    for index in range(width):
        stratum = index * BATCH_WIDTH // width
        lower = LENGTH_MIN + stratum * span // BATCH_WIDTH
        upper = LENGTH_MIN + (stratum + 1) * span // BATCH_WIDTH
        lengths.append(lower + (offsets[stratum] + batch) % (upper - lower))
    order = _stream(f"{domain}/row-order", batch)
    return [lengths[index] for index in sorted(range(width), key=order.__getitem__)]


def frozen_tasksets() -> dict:
    """Exclude every probe input and answer before generating frozen splits."""
    used_inputs = set(PROBE_INPUTS)
    used_answers = {_answer(*source) for source in PROBE_INPUTS}
    result = {}
    for phase, splits in SPLIT_COUNTS.items():
        result[phase] = {}
        for split, count in splits.items():
            domain = f"{phase}/{split}"
            result[phase][split] = rows = []
            counter = 0
            for offset in range(0, count, BATCH_WIDTH):
                width = min(BATCH_WIDTH, count - offset)
                for length in _batch_lengths(domain, offset // BATCH_WIDTH, width):
                    while True:
                        entropy = _stream(f"{domain}/input", counter)
                        counter += 1
                        start = 1 + int.from_bytes(entropy[:2], "big") % 89
                        source = (start, start + length - 1, 1)
                        answer = _answer(*source)
                        if source in used_inputs or answer in used_answers:
                            continue
                        used_inputs.add(source)
                        used_answers.add(answer)
                        rows.append(_record(source, answer))
                        break
    return result


def evaluate(task: dict, text: str) -> dict:
    """Grade bare CSV, bracketed CSV, or either with an exact Result: prefix."""
    prediction = None
    if isinstance(text, str) and len(text) <= 1024:
        body = text.strip()
        if body.startswith("Result:"):
            body = body[len("Result:"):].strip(" \t")
        if body.startswith("[") and body.endswith("]"):
            body = body[1:-1].strip(" \t")
        if CSV.fullmatch(body):
            prediction = [int(value) for value in body.split(",")]
    answer = task["answer"]
    reward = (0.0 if prediction is None else
              1.0 - _edit_distance(prediction, answer) / max(len(prediction), len(answer)))
    return {"reward": reward, "prediction": prediction, "valid_format": prediction is not None}

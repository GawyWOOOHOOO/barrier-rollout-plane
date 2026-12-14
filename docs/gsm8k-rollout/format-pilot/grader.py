"""Grade only an explicit numeric final-answer line."""
from decimal import Decimal
import re

NUMBER = r"\$?[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
MARKER = re.compile(r"Final answer:[ \t]*(.*?)", re.IGNORECASE)
BOX = rf"\\boxed\{{\s*({NUMBER})\s*\}}"
VALUES = (
    re.compile(rf"({NUMBER})\s*\.?"),
    re.compile(rf"<\s*({NUMBER})\s*>\s*\.?"),
    re.compile(rf"{BOX}\s*\.?"),
    re.compile(rf"\$\$\s*{BOX}\s*\$\$\s*\.?"),
)
TERMINATOR = re.compile(r"(?:\s*<\|(?:im_end|endoftext)\|>)+\s*$")
MODE = "gsm8k-format-pilot-v1"


def evaluate(task, text, mode=MODE):
    if mode != MODE:
        raise ValueError(f"unexpected reward mode {mode!r}")
    lines = TERMINATOR.sub("", text).rstrip().splitlines()
    marker = MARKER.fullmatch(lines[-1].strip()) if lines else None
    prediction = None
    if marker:
        for pattern in VALUES:
            match = pattern.fullmatch(marker[1])
            if match:
                prediction = match[1].replace("$", "").replace(",", "")
                break
    return {
        "reward": float(prediction is not None and Decimal(prediction) == Decimal(task["answer"])),
        "prediction": prediction,
        "valid_format": prediction is not None,
    }

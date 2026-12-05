"""Observable-length request ordering and honest per-request timing summaries.

These helpers do not simulate GPU service. A runner supplies measured timestamps.
"""

from dataclasses import asdict, dataclass
import math
import random
from typing import Mapping, Sequence


@dataclass(frozen=True)
class Request:
    request_id: str
    request_class: str
    output_budget: int
    enqueued_at: float

    def __post_init__(self):
        if not self.request_id or not self.request_class:
            raise ValueError("request identity and class must be nonempty")
        if self.output_budget < 1 or not math.isfinite(self.enqueued_at):
            raise ValueError("invalid output budget or enqueue timestamp")


class QueuePolicy:
    """FIFO or predicted length with an oldest-request aging safeguard.

    Class means must be frozen from a separate calibration set or declared as
    workload assumptions before comparisons. They are capped by the known output
    limit. Neither the predictor nor selection accepts realized completion length.
    Aging bounds bypass time at selection opportunities, not wall-clock latency:
    a running long request can still occupy a nonpreemptive worker.
    """

    def __init__(self, name: str, class_means: Mapping[str, float], aging_s: float = 0.25):
        if name not in {"fifo", "length_aging"}:
            raise ValueError("unknown queue policy")
        if not math.isfinite(aging_s) or aging_s < 0:
            raise ValueError("aging_s must be finite and nonnegative")
        if any(not math.isfinite(v) or v <= 0 for v in class_means.values()):
            raise ValueError("class means must be finite and positive")
        self.name = name
        self.class_means = dict(class_means)
        self.aging_s = aging_s

    def expected_tokens(self, request: Request) -> float:
        # Unknown classes use the declared upper bound; never guess from outcomes.
        return min(self.class_means.get(request.request_class, request.output_budget),
                   request.output_budget)

    def pick_index(self, pending: Sequence[Request], now: float) -> int | None:
        if not math.isfinite(now):
            raise ValueError("now must be finite")
        eligible = [i for i, r in enumerate(pending) if r.enqueued_at <= now]
        if not eligible:
            return None
        oldest = min(eligible, key=lambda i: (pending[i].enqueued_at, i))
        if self.name == "fifo" or now - pending[oldest].enqueued_at >= self.aging_s:
            return oldest
        return min(eligible, key=lambda i: (self.expected_tokens(pending[i]),
                                            pending[i].enqueued_at, i))


def mixed_workload(seed: int = 7, count: int = 24) -> dict:
    """Return a deterministic offered workload, without realized output lengths.

    Budgets and class priors are visible at enqueue. Six-request bursts contain
    two long and four short jobs. Seeds permute order within each burst only.
    The caller freezes this manifest before running both policy arms.
    """
    if count < 1:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    requests = []
    while len(requests) < count:
        burst = len(requests) // 6
        classes = ["long", "long", "short", "short", "short", "short"]
        rng.shuffle(classes)
        for cls in classes:
            if len(requests) == count:
                break
            i = len(requests)
            requests.append({"request_id": f"request-{i:04d}", "request_class": cls,
                             "output_budget": 64 if cls == "long" else 8,
                             "arrival_offset_s": burst * 0.1})
    return {"schema_version": 1, "seed": seed, "class_means": {"short": 8, "long": 64},
            "predictor_source": "declared class budget; no realized output length",
            "aging_s": 0.25, "requests": requests}


@dataclass(frozen=True)
class RequestTrace:
    request_id: str
    request_class: str
    enqueued_at: float
    dispatched_at: float
    first_token_at: float | None
    completed_at: float
    output_tokens: int
    accepted_tokens: int
    error: str | None = None
    prefill_started_at: float | None = None
    prefill_completed_at: float | None = None

    def __post_init__(self):
        if not self.request_id or not self.request_class:
            raise ValueError("trace identity and class must be nonempty")
        times = [self.enqueued_at, self.dispatched_at, self.completed_at]
        if any(not math.isfinite(t) for t in times) or times != sorted(times):
            raise ValueError("invalid enqueue/dispatch/completion ordering")
        if self.output_tokens < 0 or not 0 <= self.accepted_tokens <= self.output_tokens:
            raise ValueError("invalid generated/accepted token counts")
        for t in (self.first_token_at, self.prefill_started_at, self.prefill_completed_at):
            if t is not None and (not math.isfinite(t) or not self.dispatched_at <= t <= self.completed_at):
                raise ValueError("stage timestamp outside service interval")
        if self.output_tokens and self.first_token_at is None:
            raise ValueError("generated tokens require a first-token timestamp")
        if self.prefill_started_at is not None and self.prefill_completed_at is not None:
            if self.prefill_started_at > self.prefill_completed_at:
                raise ValueError("prefill completion precedes prefill start")
        if self.prefill_completed_at is not None and self.first_token_at is not None:
            if self.prefill_completed_at > self.first_token_at:
                raise ValueError("prefill completion follows first token")

    def to_dict(self) -> dict:
        return asdict(self)


def percentile(values: Sequence[float], p: float) -> float | None:
    """Linear interpolation, matching common benchmark percentile conventions."""
    if not 0 <= p <= 100 or any(not math.isfinite(v) for v in values):
        raise ValueError("invalid percentile or values")
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize_traces(traces: Sequence[RequestTrace]) -> dict:
    """Include failed jobs in counts/waits; successful jobs alone define latency.

    TTFT includes enqueue wait. Prefill/decode stages are reported only when the
    backend exposes them. Generation time is first-token to last completion and
    includes transport/host overhead; it is not a GPU kernel measurement.
    """
    if len({t.request_id for t in traces}) != len(traces):
        raise ValueError("duplicate request IDs in trace summary")
    if not traces:
        return {"requests": 0, "failures": 0, "cohorts": {}}

    def group(rows):
        successful = [t for t in rows if t.error is None]
        ttft = [t.first_token_at - t.enqueued_at for t in successful if t.first_token_at is not None]
        prefill = [t.prefill_completed_at - t.prefill_started_at for t in successful
                   if t.prefill_started_at is not None and t.prefill_completed_at is not None]
        generation = [t.completed_at - t.first_token_at for t in successful if t.first_token_at is not None]
        return {"requests": len(rows), "failures": sum(t.error is not None for t in rows),
                "output_tokens": sum(t.output_tokens for t in rows),
                "accepted_tokens": sum(t.accepted_tokens for t in rows),
                "queue_wait_p95_s": percentile([t.dispatched_at - t.enqueued_at for t in rows], 95),
                "queue_wait_max_s": max(t.dispatched_at - t.enqueued_at for t in rows),
                "ttft_p95_s": percentile(ttft, 95),
                "latency_p95_s": percentile([t.completed_at - t.enqueued_at for t in successful], 95),
                "prefill_p95_s": percentile(prefill, 95), "prefill_observations": len(prefill),
                "generation_p95_s": percentile(generation, 95)}

    result = group(traces)
    elapsed = max(t.completed_at for t in traces) - min(t.enqueued_at for t in traces)
    result.update({"elapsed_s": elapsed,
                   "accepted_tokens_per_s": result["accepted_tokens"] / elapsed if elapsed > 0 else None,
                   "cohorts": {cls: group([t for t in traces if t.request_class == cls])
                               for cls in sorted({t.request_class for t in traces})}})
    return result

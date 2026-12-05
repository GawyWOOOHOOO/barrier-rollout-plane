"""Task-specific tiny Transformer and a minimal on-policy sampling contract.

The trunk and base head are random, frozen features, not pretrained language-model
weights. Only the rank-four output-head LoRA matrices are optimized. Sampling and
scoring intentionally run an identical full-prefix forward for every token; this
slow reference path makes behavior-policy probability audits straightforward.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


MODEL_SPEC = {
    "vocab": 12,
    "output_vocab": 8,
    "dimension": 32,
    "heads": 2,
    "layers": 1,
    "feedforward": 64,
    "context": 32,
    "lora_rank": 4,
    "lora_scale": 1.0,
    "temperature": 1.0,
    "dropout": 0.0,
}


def make_prompt(task: int, digit: int) -> list[int]:
    """Build the fixed four-token prompt; task is 9 (copy) or 10 (count)."""
    if type(task) is not int or task not in (9, 10):
        raise ValueError("task must be 9 (copy) or 10 (count)")
    if type(digit) is not int or not 0 <= digit < 8:
        raise ValueError("digit must be an integer in [0, 8)")
    return [8, task, digit, 11]


def _prompt(prompt: Sequence[int]) -> list[int]:
    prompt = list(prompt)
    if len(prompt) != 4 or prompt[0] != 8 or prompt[3] != 11:
        raise ValueError("prompt must have format [8, task, digit, 11]")
    if prompt != make_prompt(prompt[1], prompt[2]):
        raise ValueError("invalid prompt")
    if any(type(token) is not int for token in prompt):
        raise ValueError("prompt tokens must be integers")
    return prompt


def _length(length: int) -> None:
    if type(length) is not int or not 1 <= length <= MODEL_SPEC["context"] - 4:
        raise ValueError("response length must be in [1, 28]")


def target_tokens(prompt: Sequence[int], length: int) -> list[int]:
    prompt = _prompt(prompt)
    _length(length)
    if prompt[1] == 9:
        return [prompt[2]] * length
    return [(prompt[2] + position + 1) % 8 for position in range(length)]


def _tokens(tokens: Sequence[int]) -> list[int]:
    tokens = list(tokens)
    _length(len(tokens))
    if any(type(token) is not int or not 0 <= token < 8 for token in tokens):
        raise ValueError("response tokens must be integers in [0, 8)")
    return tokens


def reward(prompt: Sequence[int], tokens: Sequence[int]) -> float:
    """Deterministic terminal reward: fraction of target digits matched."""
    tokens = _tokens(tokens)
    target = target_tokens(prompt, len(tokens))
    return sum(a == b for a, b in zip(tokens, target)) / len(tokens)


class TinyPolicy(nn.Module):
    """One causal attention block with a frozen trunk and a LoRA digit head."""

    def __init__(self) -> None:
        super().__init__()
        d = MODEL_SPEC["dimension"]
        self.token_embedding = nn.Embedding(MODEL_SPEC["vocab"], d)
        self.position_embedding = nn.Embedding(MODEL_SPEC["context"], d)
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.attention_out = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.feedforward = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, d))
        self.final_norm = nn.LayerNorm(d)
        self.base_head = nn.Linear(d, MODEL_SPEC["output_vocab"], bias=False)
        self.lora_a = nn.Parameter(torch.empty(MODEL_SPEC["lora_rank"], d))
        self.lora_b = nn.Parameter(torch.zeros(MODEL_SPEC["output_vocab"], MODEL_SPEC["lora_rank"]))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name in ("lora_a", "lora_b"))

    @property
    def device(self) -> torch.device:
        return self.lora_a.device

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2 or not 1 <= token_ids.shape[1] <= MODEL_SPEC["context"]:
            raise ValueError("token_ids must have shape [batch, time] with time in [1, 32]")
        length = token_ids.shape[1]
        x = self.token_embedding(token_ids) + self.position_embedding(
            torch.arange(length, device=token_ids.device)
        )[None, :, :]
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        batch = x.shape[0]
        heads = MODEL_SPEC["heads"]
        width = MODEL_SPEC["dimension"] // heads
        q, k, v = [t.reshape(batch, length, heads, width).transpose(1, 2) for t in (q, k, v)]
        attention = (q @ k.transpose(-2, -1)) / math.sqrt(width)
        causal_mask = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        attention = attention.masked_fill(causal_mask, float("-inf"))
        context = (F.softmax(attention, dim=-1) @ v).transpose(1, 2).reshape(batch, length, -1)
        x = x + self.attention_out(context)
        x = x + self.feedforward(self.norm2(x))
        x = self.final_norm(x)
        return self.base_head(x) + F.linear(F.linear(x, self.lora_a), self.lora_b)

    def policy_hash(self) -> str:
        """Hash architecture plus all tensor bytes; includes frozen policy state."""
        digest = hashlib.sha256(json.dumps(MODEL_SPEC, sort_keys=True).encode())
        for name, tensor in sorted(self.state_dict().items()):
            cpu = tensor.detach().cpu().contiguous()
            digest.update(json.dumps([name, str(cpu.dtype), list(cpu.shape)]).encode())
            # Tiny tensors: avoid depending on Torch's optional NumPy bridge.
            digest.update(bytes(cpu.view(torch.uint8).reshape(-1).tolist()))
        return digest.hexdigest()


def make_model(seed: int, device: str = "cpu") -> TinyPolicy:
    """Initialize on CPU under isolated RNG state, then move to the device."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = TinyPolicy()
    return model.to(device).eval()


def _next_logprobs(model: TinyPolicy, prefix: list[int]) -> torch.Tensor:
    tokens = torch.tensor([prefix], dtype=torch.long, device=model.device)
    return F.log_softmax(model(tokens)[0, -1].float(), dim=-1)


def sample(model: TinyPolicy, prompt: Sequence[int], length: int, seed: int) -> dict:
    """Sample an exact budget of digit tokens and persist behavior log-probs.

    RNG stays on CPU so a per-sample seed never alters a process-global RNG or
    depends on dispatch order. There is no EOS or top-k truncation. The model
    must use eval mode; this backend has no dropout or mutable forward buffers.
    """
    prefix = _prompt(prompt)
    _length(length)
    if model.training:
        raise ValueError("sampling requires model.eval()")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    token_ids, behavior_logprobs, token_timestamps = [], [], []
    with torch.no_grad():
        for _ in range(length):
            logprobs = _next_logprobs(model, prefix)
            token = int(torch.multinomial(logprobs.exp().cpu(), 1, generator=generator).item())
            token_ids.append(token)
            behavior_logprobs.append(float(logprobs[token].item()))
            token_timestamps.append(time.perf_counter())
            prefix.append(token)
    return {"token_ids": token_ids, "behavior_logprobs": behavior_logprobs,
            "token_timestamps": token_timestamps}


def score(model: TinyPolicy, prompt: Sequence[int], tokens: Sequence[int]) -> torch.Tensor:
    """Differentiable per-token replay, matching every sampling prefix shape."""
    prefix = _prompt(prompt)
    tokens = _tokens(tokens)
    if model.training:
        raise ValueError("scoring requires model.eval(); eval does not disable gradients")
    values = []
    for token in tokens:
        values.append(_next_logprobs(model, prefix)[token])
        prefix.append(token)
    return torch.stack(values)


def greedy(model: TinyPolicy, prompt: Sequence[int], length: int) -> list[int]:
    """Fixed-budget greedy evaluation using the same constrained distribution."""
    prefix = _prompt(prompt)
    _length(length)
    if model.training:
        raise ValueError("greedy evaluation requires model.eval()")
    tokens = []
    with torch.no_grad():
        for _ in range(length):
            token = int(_next_logprobs(model, prefix).argmax().item())
            tokens.append(token)
            prefix.append(token)
    return tokens

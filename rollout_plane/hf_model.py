"""Pinned SmolLM2/PEFT rollout backend with an audited digit distribution.

This is constrained generation, not unrestricted language-model sampling. Each
next-token distribution renormalizes only the eight single-token digits 0..7.
Rollout and learner both use eager attention, eval mode, no KV cache, identical
per-token prefix shapes, and FP32 log-softmax. The trainer must audit replayed
log-probabilities before updating. Frozen revision and tensor hashes identify
policies; no server, remote model code, or inference API is involved.

Reused components: Transformers (Apache-2.0), PEFT (Apache-2.0), and pretrained
HuggingFaceTB/SmolLM2-135M-Instruct (Apache-2.0). See their upstream repositories
and https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct .
"""

from __future__ import annotations

import hashlib
import ctypes
import json
import re
import time
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .model import _prompt, make_prompt


MODEL_NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
# Verified against tokenizer.json at the immutable revision, and checked at load.
DIGIT_TOKEN_IDS = tuple(range(32, 40))
BACKEND_SPEC = {
    "model": MODEL_NAME,
    "revision": MODEL_REVISION,
    "attention": "eager",
    "cache": False,
    "temperature": 1.0,
    "support": list(DIGIT_TOKEN_IDS),
    "lora_rank": 4,
    "lora_alpha": 4,
    "lora_dropout": 0.0,
    "target_modules": ["q_proj", "v_proj"],
    "prompt_version": 1,
}


def _length(length: int) -> None:
    if type(length) is not int or not 1 <= length <= 256:
        raise ValueError("HF response length must be in [1, 256]")


def _response(tokens: Sequence[int]) -> list[int]:
    tokens = list(tokens)
    _length(len(tokens))
    if any(type(token) is not int or token not in DIGIT_TOKEN_IDS for token in tokens):
        raise ValueError("HF response tokens must be pinned tokenizer digit IDs 32..39")
    return tokens


def target_tokens(prompt: Sequence[int], length: int) -> list[int]:
    prompt = _prompt(prompt)
    _length(length)
    return [DIGIT_TOKEN_IDS[prompt[2] if prompt[1] == 9 else (prompt[2] + i + 1) % 8]
            for i in range(length)]


def reward(prompt: Sequence[int], tokens: Sequence[int]) -> float:
    tokens = _response(tokens)
    target = target_tokens(prompt, len(tokens))
    return sum(a == b for a, b in zip(tokens, target)) / len(tokens)


class HFPolicy(nn.Module):
    def __init__(self, model: nn.Module, tokenizer, revision: str = MODEL_REVISION) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.revision = revision
        for digit, token in enumerate(DIGIT_TOKEN_IDS):
            if tokenizer.encode(str(digit), add_special_tokens=False) != [token]:
                raise ValueError("tokenizer digit IDs disagree with the pinned contract")
        self.eval()

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def encode_prompt(self, prompt: Sequence[int]) -> list[int]:
        prompt = _prompt(prompt)
        digit = prompt[2]
        if prompt[1] == 9:
            instruction = f"Repeat the digit {digit}. Use only digits 0 through 7.\nAnswer:"
        else:
            instruction = (
                f"Count forward after {digit}, wrapping from 7 to 0. "
                "Use only digits 0 through 7.\nAnswer:"
            )
        return self.tokenizer.encode(instruction, add_special_tokens=True)

    def next_logprobs(self, prefix: list[int]) -> torch.Tensor:
        tokens = torch.tensor([prefix], dtype=torch.long, device=self.device)
        result = self.model(input_ids=tokens, use_cache=False, return_dict=True)
        # Normalize AFTER selecting support; these are constrained-policy probs.
        logits = result.logits[0, -1, list(DIGIT_TOKEN_IDS)].float()
        return F.log_softmax(logits, dim=-1)

    def policy_hash(self) -> str:
        """Hash the immutable contract and every parameter/buffer, including base."""
        contract = dict(BACKEND_SPEC, revision=self.revision)
        digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode())
        for name, tensor in sorted(self.model.state_dict().items()):
            cpu = tensor.detach().cpu().contiguous()
            digest.update(json.dumps([name, str(cpu.dtype), list(cpu.shape)]).encode())
            # Read contiguous CPU storage directly without an optional NumPy bridge.
            digest.update(ctypes.string_at(cpu.data_ptr(), cpu.numel() * cpu.element_size()))
        return digest.hexdigest()


def make_model(seed: int, device: str = "cpu") -> HFPolicy:
    """Load frozen public weights and initialize q/v LoRA under isolated CPU RNG."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not re.fullmatch(r"[0-9a-f]{40}", MODEL_REVISION):
        raise ValueError("model revision must be an immutable commit")
    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, revision=MODEL_REVISION, trust_remote_code=False
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        base = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            revision=MODEL_REVISION,
            torch_dtype=dtype,
            attn_implementation="eager",
            trust_remote_code=False,
            use_safetensors=True,
        )
        base.config.use_cache = False
        config = LoraConfig(
            task_type="CAUSAL_LM",
            r=4,
            lora_alpha=4,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            bias="none",
        )
        model = get_peft_model(base, config, autocast_adapter_dtype=True)
    # Explicit FP32 optimizer state/parameters even when base CUDA weights are FP16.
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    return HFPolicy(model.to(device), tokenizer).eval()


def sample(model: HFPolicy, prompt: Sequence[int], length: int, seed: int) -> dict:
    _length(length)
    if model.training:
        raise ValueError("sampling requires model.eval()")
    prefix = model.encode_prompt(prompt)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    token_ids, behavior_logprobs, token_timestamps = [], [], []
    with torch.no_grad():
        for _ in range(length):
            logprobs = model.next_logprobs(prefix)
            digit = int(torch.multinomial(logprobs.exp().cpu(), 1, generator=generator).item())
            token = DIGIT_TOKEN_IDS[digit]
            token_ids.append(token)
            behavior_logprobs.append(float(logprobs[digit].item()))
            token_timestamps.append(time.perf_counter())
            prefix.append(token)
    return {"token_ids": token_ids, "behavior_logprobs": behavior_logprobs,
            "token_timestamps": token_timestamps}


def score(model: HFPolicy, prompt: Sequence[int], tokens: Sequence[int]) -> torch.Tensor:
    tokens = _response(tokens)
    if model.training:
        raise ValueError("scoring requires model.eval(); gradients remain enabled")
    prefix = model.encode_prompt(prompt)
    logprobs = []
    for token in tokens:
        logprobs.append(model.next_logprobs(prefix)[token - DIGIT_TOKEN_IDS[0]])
        prefix.append(token)
    return torch.stack(logprobs)


def greedy(model: HFPolicy, prompt: Sequence[int], length: int) -> list[int]:
    _length(length)
    if model.training:
        raise ValueError("greedy evaluation requires model.eval()")
    prefix = model.encode_prompt(prompt)
    tokens = []
    with torch.no_grad():
        for _ in range(length):
            token = DIGIT_TOKEN_IDS[int(model.next_logprobs(prefix).argmax().item())]
            tokens.append(token)
            prefix.append(token)
    return tokens

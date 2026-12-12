"""Standalone full-vocabulary text policies for the v2 barrier experiment.

The tiny byte policy is an untrained CPU contract fixture, not a pretrained
language model or evidence of learning quality. The HF factory reuses the pinned
SmolLM2/PEFT loader from hf_model, but never its constrained-digit distribution.
Both paths replay the same full prefix for each token, without a KV cache, at
temperature one and in eval mode. EOS is included in the scored trajectory and
excluded from decoded text. No top-k, grammar, digit mask, or length oracle is
applied to either distribution.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math

import torch
from torch import nn
from torch.nn import functional as F


MAX_NEW_TOKENS = 256
_TINY_SPEC = {"architecture": "frozen-byte-gru", "vocab_size": 257,
              "hidden_size": 32, "layers": 1, "lora_rank": 4,
              "lora_scale": 1.0, "max_context": 4096}


def _seed(seed):
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")


def _cap(max_new_tokens):
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
        raise ValueError("max_new_tokens must be an integer in [1, 256]")


class _ByteLoRA(nn.Module):
    """Random frozen recurrent features with a real trainable low-rank head."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(257, 32)
        self.trunk = nn.GRU(32, 32, num_layers=1, batch_first=True)
        self.base_head = nn.Linear(32, 257, bias=False)
        self.lora_a = nn.Parameter(torch.empty(4, 32))
        self.lora_b = nn.Parameter(torch.zeros(257, 4))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name in {"lora_a", "lora_b"})

    def forward(self, input_ids):
        hidden, _ = self.trunk(self.embedding(input_ids))
        return self.base_head(hidden) + F.linear(F.linear(hidden, self.lora_a), self.lora_b)


class TextPolicy(nn.Module):
    """Small adapter exposing common text rollout/scoring/state-dict semantics."""

    def __init__(self, model, *, backend, tokenizer=None, revision=None):
        super().__init__()
        if backend not in {"tiny", "hf"}:
            raise ValueError("backend must be tiny or hf")
        self.model = model
        self.backend = backend
        self.tokenizer = tokenizer
        if backend == "tiny":
            self.eos_token_id = 0
            self.vocab_size = 257
            self.max_context = _TINY_SPEC["max_context"]
            self._contract = dict(_TINY_SPEC)
        else:
            if tokenizer is None or type(tokenizer.eos_token_id) is not int:
                raise ValueError("HF tokenizer must define one integer eos_token_id")
            self.eos_token_id = tokenizer.eos_token_id
            self.vocab_size = int(model.config.vocab_size)
            self.max_context = int(model.config.max_position_embeddings)
            if not 0 <= self.eos_token_id < self.vocab_size:
                raise ValueError("HF EOS is outside the model vocabulary")
            self._contract = {"model": "HuggingFaceTB/SmolLM2-135M-Instruct",
                              "revision": revision, "vocab_size": self.vocab_size,
                              "max_context": self.max_context, "lora_rank": 4,
                              "lora_alpha": 4, "lora_dropout": 0.0,
                              "target_modules": ["q_proj", "v_proj"],
                              "attention": "eager"}
        self._contract.update(schema="text-policy-v2", backend=backend, temperature=1.0,
                              support="full-model-vocabulary", cache=False,
                              eos_token_id=self.eos_token_id, prompt_format="raw-text",
                              eos_in_trajectory=True, decode_without_terminal_eos=True)
        self.eval()

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _encode(self, prompt):
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        if self.backend == "tiny":
            # IDs 1..256 encode raw UTF-8 bytes; 0 is EOS and the empty-prefix seed.
            tokens = [byte + 1 for byte in prompt.encode("utf-8")]
        else:
            tokens = self.tokenizer.encode(prompt, add_special_tokens=True)
        if not tokens:
            tokens = [self.eos_token_id]
        if any(type(token) is not int or not 0 <= token < self.vocab_size for token in tokens):
            raise ValueError("encoded prompt contains an invalid token")
        return list(tokens)

    def _decode(self, tokens):
        if tokens and tokens[-1] == self.eos_token_id:
            tokens = tokens[:-1]
        if self.backend == "tiny":
            return bytes(token - 1 for token in tokens).decode("utf-8", errors="replace")
        return self.tokenizer.decode(tokens, skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)

    def decode(self, tokens: list[int]) -> str:
        """Decode validated trajectory IDs, removing only a terminal EOS.

        An empty list decodes to empty text. Nonempty trajectories may contain
        EOS only as their last token, so decoded reward evidence never silently
        ignores tokens after a claimed stopping point.
        """
        if not isinstance(tokens, list):
            raise ValueError("trajectory tokens must be a list")
        if len(tokens) > MAX_NEW_TOKENS:
            raise ValueError("trajectory exceeds the supported response cap")
        if any(type(token) is not int or not 0 <= token < self.vocab_size for token in tokens):
            raise ValueError("trajectory token is outside the full vocabulary")
        if self.eos_token_id in tokens[:-1]:
            raise ValueError("EOS must occur at most once, as the final trajectory token")
        return self._decode(tokens) if tokens else ""

    def validate_sample(self, prompt: str, payload: dict, max_new_tokens: int) -> None:
        """Validate token-derived reward evidence before reward or policy replay.

        This checks structural evidence, not whether claimed log probabilities
        match the model. The learner must still replay score() and enforce its
        declared behavior-probability tolerance before accumulating gradients.
        Extra durable metadata fields are allowed.
        """
        _cap(max_new_tokens)
        self._prefix(prompt, max_new_tokens)
        if not isinstance(payload, dict):
            raise ValueError("sample payload must be a dictionary")
        tokens = payload.get("token_ids")
        text = self.decode(tokens)
        if not tokens or len(tokens) > max_new_tokens:
            raise ValueError("sample must contain 1..max_new_tokens trajectory tokens")
        if not isinstance(payload.get("text"), str) or payload["text"] != text:
            raise ValueError("sample text does not match decoded trajectory tokens")
        expected_stop = "eos" if tokens[-1] == self.eos_token_id else "length"
        if payload.get("stop_reason") != expected_stop:
            raise ValueError("sample stop reason does not match its terminal token")
        if expected_stop == "length" and len(tokens) != max_new_tokens:
            raise ValueError("a non-EOS trajectory must exhaust its response cap")
        logprobs = payload.get("behavior_logprobs")
        if not isinstance(logprobs, list) or len(logprobs) != len(tokens):
            raise ValueError("behavior log probabilities must align with trajectory tokens")
        for value in logprobs:
            if type(value) not in (int, float):
                raise ValueError("behavior log probabilities must be finite nonpositive numbers")
            try:
                valid = value <= 0 and math.isfinite(value)
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError("behavior log probabilities must be finite nonpositive numbers")

    def _next_logprobs(self, prefix):
        token_ids = torch.tensor([prefix], dtype=torch.long, device=self.device)
        if self.backend == "tiny":
            logits = self.model(token_ids)[0, -1]
        else:
            logits = self.model(input_ids=token_ids, use_cache=False, return_dict=True).logits[0, -1]
        if logits.ndim != 1 or logits.numel() != self.vocab_size:
            raise ValueError("model output does not match its full vocabulary")
        return F.log_softmax(logits.float(), dim=-1)

    def _prefix(self, prompt, length):
        if self.training or self.model.training:
            raise ValueError("text policies require eval mode; eval preserves learner gradients")
        prefix = self._encode(prompt)
        if len(prefix) + length > self.max_context:
            raise ValueError("prompt plus response budget exceeds the model context")
        return prefix

    def sample(self, prompt: str, max_new_tokens: int, seed: int) -> dict:
        _cap(max_new_tokens)
        _seed(seed)
        prefix = self._prefix(prompt, max_new_tokens)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        token_ids, behavior_logprobs = [], []
        stop_reason = "length"
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logprobs = self._next_logprobs(prefix)
                if not bool(torch.isfinite(logprobs).all().item()):
                    raise ValueError("model produced nonfinite log probabilities")
                token = int(torch.multinomial(logprobs.exp().cpu(), 1, generator=generator).item())
                token_ids.append(token)
                behavior_logprobs.append(float(logprobs[token].item()))
                prefix.append(token)
                if token == self.eos_token_id:
                    stop_reason = "eos"
                    break
        return {"token_ids": token_ids, "behavior_logprobs": behavior_logprobs,
                "text": self.decode(token_ids), "stop_reason": stop_reason}

    def score(self, prompt: str, tokens: list[int]) -> torch.Tensor:
        if not isinstance(tokens, list):
            raise ValueError("trajectory tokens must be a list")
        _cap(len(tokens))
        if any(type(token) is not int or not 0 <= token < self.vocab_size for token in tokens):
            raise ValueError("trajectory token is outside the full vocabulary")
        if self.eos_token_id in tokens[:-1]:
            raise ValueError("EOS must occur at most once, as the final trajectory token")
        prefix = self._prefix(prompt, len(tokens))
        values = []
        for token in tokens:
            values.append(self._next_logprobs(prefix)[token])
            prefix.append(token)
        return torch.stack(values)

    def policy_hash(self) -> str:
        """Hash the probability contract and all base/adapter/buffer tensor bytes."""
        digest = hashlib.sha256(json.dumps(self._contract, sort_keys=True).encode())
        for name, tensor in sorted(self.state_dict().items()):
            cpu = tensor.detach().cpu().contiguous()
            digest.update(json.dumps([name, str(cpu.dtype), list(cpu.shape)]).encode())
            digest.update(ctypes.string_at(cpu.data_ptr(), cpu.numel() * cpu.element_size()))
        return digest.hexdigest()


def make_policy(backend: str, seed: int, device="cpu") -> TextPolicy:
    """Build a byte fixture or the pinned pretrained full-vocabulary HF policy."""
    _seed(seed)
    if backend == "tiny":
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = _ByteLoRA()
        return TextPolicy(model.to(device), backend="tiny")
    if backend == "hf":
        # Reuse loading/LoRA only. The old constrained sample/score paths remain
        # untouched and are deliberately never invoked by this adapter.
        from .hf_model import MODEL_REVISION, make_model
        loaded = make_model(seed, device)
        return TextPolicy(loaded.model, backend="hf", tokenizer=loaded.tokenizer,
                          revision=MODEL_REVISION)
    raise ValueError("backend must be tiny or hf")

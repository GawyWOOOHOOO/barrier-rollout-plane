import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from rollout_plane.text_policy_v2 import TextPolicy, make_policy


class TinyTextPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_sample_score_probability_parity_and_rng_isolation(self):
        rng = torch.random.get_rng_state().clone()
        policy = make_policy("tiny", 7)
        before = policy.policy_hash()
        record = policy.sample("Compute 2 + 3. Answer:", 12, 31)
        replay = policy.score("Compute 2 + 3. Answer:", record["token_ids"])
        self.assertTrue(torch.equal(replay.detach(), torch.tensor(record["behavior_logprobs"])))
        self.assertTrue(replay.requires_grad)
        self.assertEqual(record, policy.sample("Compute 2 + 3. Answer:", 12, 31))
        self.assertIsNone(policy.validate_sample("Compute 2 + 3. Answer:", record, 12))
        self.assertEqual(before, policy.policy_hash())
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_eos_is_included_exactly_once_and_scored(self):
        policy = make_policy("tiny", 0)
        calls = []
        def logits(prefix):
            calls.append(tuple(prefix))
            values = torch.full((257,), -1000.0)
            values[0] = 0.0
            return torch.log_softmax(values, dim=-1)
        with patch.object(policy, "_next_logprobs", side_effect=logits):
            record = policy.sample("question", 8, 3)
            self.assertEqual(record, {"token_ids": [0], "behavior_logprobs": [0.0],
                                      "text": "", "stop_reason": "eos"})
            replay = policy.score("question", record["token_ids"])
        self.assertEqual(replay.tolist(), [0.0])
        self.assertEqual(len(calls), 2)  # one generation forward and one replay forward
        with self.assertRaisesRegex(ValueError, "EOS"):
            policy.score("question", [0, 1])
        with self.assertRaisesRegex(ValueError, "EOS"):
            policy.score("question", [0, 0])

    def test_cap_stopping_and_byte_decoding(self):
        policy = make_policy("tiny", 0)
        values = torch.full((257,), -1000.0)
        values[ord("7") + 1] = 0.0
        with patch.object(policy, "_next_logprobs", return_value=torch.log_softmax(values, dim=-1)):
            record = policy.sample("", 3, 0)
        self.assertEqual(record["token_ids"], [ord("7") + 1] * 3)
        self.assertEqual(record["text"], "777")
        self.assertEqual(record["stop_reason"], "length")
        self.assertEqual(len(record["behavior_logprobs"]), 3)

    def test_eos_at_exact_cap_takes_eos_stop_reason(self):
        policy = make_policy("tiny", 0)
        first = torch.full((257,), -1000.0)
        first[ord("5") + 1] = 0.0
        last = torch.full((257,), -1000.0)
        last[0] = 0.0
        with patch.object(policy, "_next_logprobs", side_effect=[first, last]):
            record = policy.sample("x", 2, 0)
        self.assertEqual(record["token_ids"], [ord("5") + 1, 0])
        self.assertEqual(record["text"], "5")
        self.assertEqual(record["stop_reason"], "eos")
        self.assertIsNone(policy.validate_sample("x", record, 2))

    def test_public_decode_checks_vocabulary_and_eos(self):
        policy = make_policy("tiny", 0)
        self.assertEqual(policy.decode([]), "")
        self.assertEqual(policy.decode([ord("5") + 1, 0]), "5")
        self.assertEqual(policy.decode([0]), "")
        for tokens in ([0, 1], [0, 0], [-1], [257], [True], (1,)):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                policy.decode(tokens)

    def test_validate_sample_rejects_tampered_reward_and_stopping_evidence(self):
        policy = make_policy("tiny", 0)
        valid = {"token_ids": [ord("5") + 1, 0], "behavior_logprobs": [-2.0, -3.0],
                 "text": "5", "stop_reason": "eos", "source_id": "allowed-metadata"}
        self.assertIsNone(policy.validate_sample("question", valid, 8))
        self.assertIsNone(policy.validate_sample("question", valid, 2))  # EOS exactly at cap
        corruptions = [dict(valid, text="999"), dict(valid, stop_reason="length"),
                       dict(valid, behavior_logprobs=[-2.0]),
                       dict(valid, behavior_logprobs=[-2.0, float("nan")]),
                       dict(valid, behavior_logprobs=[float("-inf"), -3.0]),
                       dict(valid, behavior_logprobs=[-2.0, float("inf")]),
                       dict(valid, behavior_logprobs=[-2.0, 0.01]),
                       dict(valid, behavior_logprobs=[False, -3.0]),
                       dict(valid, behavior_logprobs=["-2.0", -3.0]),
                       dict(valid, token_ids=[0, 1]),
                       dict(valid, token_ids=[], text="", behavior_logprobs=[])]
        for corrupted in corruptions:
            with self.subTest(payload=corrupted), self.assertRaises(ValueError):
                policy.validate_sample("question", corrupted, 8)
        with self.assertRaises(ValueError):
            policy.validate_sample("question", valid, 1)  # cap overflow
        with self.assertRaises(ValueError):
            policy.validate_sample("x" * 4096, valid, 8)

    def test_validate_sample_requires_cap_exhaustion_without_eos(self):
        policy = make_policy("tiny", 0)
        valid = {"token_ids": [ord("5") + 1], "behavior_logprobs": [-2.0],
                 "text": "5", "stop_reason": "length"}
        self.assertIsNone(policy.validate_sample("question", valid, 1))
        with self.assertRaisesRegex(ValueError, "exhaust"):
            policy.validate_sample("question", valid, 2)
        with self.assertRaisesRegex(ValueError, "stop"):
            policy.validate_sample("question", dict(valid, stop_reason="eos"), 1)

    def test_nonzero_lora_gradient_state_roundtrip_and_frozen_base(self):
        policy = make_policy("tiny", 9)
        initial = copy.deepcopy(policy.state_dict())
        old_hash = policy.policy_hash()
        optimizer = torch.optim.SGD([p for p in policy.parameters() if p.requires_grad], lr=0.1)
        # A unit objective checks update plumbing, not task reward or learning.
        loss = -policy.score("Answer:", [ord("5") + 1, 0]).sum()
        loss.backward()
        self.assertGreater(policy.model.lora_b.grad.abs().sum().item(), 0)
        optimizer.step()
        self.assertNotEqual(old_hash, policy.policy_hash())
        for name, parameter in policy.named_parameters():
            if not parameter.requires_grad:
                self.assertIsNone(parameter.grad)
                self.assertTrue(torch.equal(parameter, initial[name]))
        restored = make_policy("tiny", 100)
        restored.load_state_dict(policy.state_dict())
        self.assertEqual(restored.policy_hash(), policy.policy_hash())
        policy.load_state_dict(initial)
        self.assertEqual(old_hash, policy.policy_hash())

    def test_hash_identifies_base_as_well_as_adapters(self):
        policy = make_policy("tiny", 2)
        self.assertEqual(policy.policy_hash(), make_policy("tiny", 2).policy_hash())
        before = policy.policy_hash()
        with torch.no_grad():
            policy.model.embedding.weight[0, 0].add_(1)
        self.assertNotEqual(before, policy.policy_hash())

    def test_invalid_contract_inputs_and_train_mode_fail_closed(self):
        policy = make_policy("tiny", 0)
        for cap in (0, 257, True):
            with self.assertRaises(ValueError):
                policy.sample("x", cap, 0)
        for tokens in ([], [-1], [257], [True]):
            with self.assertRaises(ValueError):
                policy.score("x", tokens)
        with self.assertRaises(ValueError):
            policy.sample("x" * 4096, 1, 0)
        with self.assertRaises(ValueError):
            make_policy("unknown", 0)
        with self.assertRaises(ValueError):
            make_policy("tiny", True)
        policy.train()
        with self.assertRaisesRegex(ValueError, "eval"):
            policy.sample("x", 1, 0)
        with self.assertRaisesRegex(ValueError, "eval"):
            policy.score("x", [1])


class _Tokenizer:
    eos_token_id = 0
    def encode(self, prompt, add_special_tokens):
        assert add_special_tokens
        return [1, 2]
    def decode(self, tokens, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "".join(str(token) for token in tokens)


class _HFModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor([-2., -1., 0., 1., 2., 3., 4.]))
        self.config = SimpleNamespace(vocab_size=7, max_position_embeddings=256)
        self.prefixes = []
    def forward(self, input_ids, use_cache, return_dict):
        assert not use_cache and return_dict
        self.prefixes.append(tuple(input_ids[0].tolist()))
        return SimpleNamespace(logits=self.logits.expand(1, input_ids.shape[1], 7))


class FullVocabularyHFContractTests(unittest.TestCase):
    def test_fake_hf_factory_replays_entire_vocabulary_without_mask(self):
        fake = _HFModel()
        loaded = SimpleNamespace(model=fake, tokenizer=_Tokenizer())
        with patch("rollout_plane.hf_model.make_model", return_value=loaded) as load:
            policy = make_policy("hf", 42)
        load.assert_called_once_with(42, "cpu")
        self.assertTrue(torch.equal(policy._next_logprobs([1]), torch.log_softmax(fake.logits, dim=-1)))
        record = policy.sample("Return 5", 4, 17)
        self.assertIsNone(policy.validate_sample("Return 5", record, 4))
        rollout_prefixes = list(fake.prefixes[1:])
        replay = policy.score("Return 5", record["token_ids"])
        self.assertEqual(rollout_prefixes, fake.prefixes[1 + len(record["token_ids"]):])
        self.assertTrue(torch.equal(replay.detach(), torch.tensor(record["behavior_logprobs"])))
        replay.sum().backward()
        self.assertGreater(fake.logits.grad.abs().sum().item(), 0)
        self.assertIn(record["stop_reason"], {"eos", "length"})

    def test_fake_hf_eos_is_not_decoded_and_invalid_eos_rejected(self):
        fake = _HFModel()
        with torch.no_grad():
            fake.logits.fill_(-1000)
            fake.logits[0] = 0
        policy = TextPolicy(fake, backend="hf", tokenizer=_Tokenizer(), revision="test-fixture")
        record = policy.sample("Return 5", 4, 0)
        self.assertEqual(record["token_ids"], [0])
        self.assertEqual(record["text"], "")
        self.assertEqual(record["stop_reason"], "eos")
        self.assertIsNone(policy.validate_sample("Return 5", record, 4))
        self.assertEqual(policy.decode(record["token_ids"]), "")
        self.assertEqual(policy.score("Return 5", [0]).tolist(), [0.0])


if __name__ == "__main__":
    unittest.main()

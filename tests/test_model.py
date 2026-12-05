import unittest
from types import SimpleNamespace

import torch

from rollout_plane.model import greedy, make_model, make_prompt, reward, sample, score, target_tokens


class TinyPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_task_targets_and_reward(self):
        self.assertEqual(target_tokens(make_prompt(9, 3), 2), [3, 3])
        self.assertEqual(target_tokens(make_prompt(10, 6), 4), [7, 0, 1, 2])
        self.assertEqual(reward(make_prompt(10, 6), [7, 0, 1, 2]), 1.0)
        self.assertEqual(reward(make_prompt(9, 3), [3, 4]), 0.5)

    def test_sampling_replays_exact_behavior_probabilities(self):
        model = make_model(7)
        prompt = make_prompt(10, 5)
        record = sample(model, prompt, 8, 123)
        replay = score(model, prompt, record["token_ids"])
        self.assertTrue(torch.equal(replay.detach(), torch.tensor(record["behavior_logprobs"])))
        self.assertTrue(replay.requires_grad)
        repeat = sample(model, prompt, 8, 123)
        self.assertEqual(record["token_ids"], repeat["token_ids"])
        self.assertEqual(record["behavior_logprobs"], repeat["behavior_logprobs"])
        self.assertEqual(record["token_timestamps"], sorted(record["token_timestamps"]))
        self.assertEqual(len(record["token_ids"]), 8)
        self.assertEqual(len(greedy(model, prompt, 8)), 8)

    def test_rng_isolation_and_hash(self):
        state = torch.random.get_rng_state().clone()
        model = make_model(42)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        sample(model, make_prompt(9, 1), 2, 789)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(model.policy_hash(), make_model(42).policy_hash())
        self.assertNotEqual(model.policy_hash(), make_model(43).policy_hash())

    def test_optimizer_updates_only_lora_and_changes_policy(self):
        model = make_model(5)
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        before_hash = model.policy_hash()
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
        prompt = make_prompt(9, 3)
        loss = -reward(prompt, [3, 3]) * score(model, prompt, [3, 3]).sum()
        loss.backward()
        optimizer.step()
        self.assertNotEqual(before_hash, model.policy_hash())
        self.assertTrue(torch.isfinite(loss))
        changed = []
        for name, parameter in model.named_parameters():
            if not torch.equal(before[name], parameter):
                changed.append(name)
            if not parameter.requires_grad:
                self.assertIsNone(parameter.grad)
                self.assertTrue(torch.equal(before[name], parameter))
        self.assertEqual(changed, ["lora_b"])

    def test_causal_prefix_logits_do_not_depend_on_future_tokens(self):
        model = make_model(0)
        left = torch.tensor([[8, 9, 3, 11, 1, 2]])
        right = torch.tensor([[8, 9, 3, 11, 7, 7]])
        self.assertTrue(torch.equal(model(left)[:, :4], model(right)[:, :4]))

    def test_contract_rejects_bad_inputs_and_train_mode(self):
        model = make_model(0)
        for length in (0, 29, True):
            with self.assertRaises(ValueError):
                sample(model, make_prompt(9, 1), length, 0)
        with self.assertRaises(ValueError):
            score(model, make_prompt(9, 1), [8])
        with self.assertRaises(ValueError):
            reward([8, 9, 0, 10], [1])
        model.train()
        with self.assertRaises(ValueError):
            sample(model, make_prompt(9, 1), 2, 0)
        with self.assertRaises(ValueError):
            score(model, make_prompt(9, 1), [1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_sampling_scoring_parity(self):
        model = make_model(7, "cuda")
        prompt = make_prompt(10, 5)
        record = sample(model, prompt, 8, 123)
        replay = score(model, prompt, record["token_ids"])
        self.assertTrue(torch.equal(replay.detach().cpu(), torch.tensor(record["behavior_logprobs"])))


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        if text in "01234567" and len(text) == 1:
            return [32 + int(text)]
        return [8, 9, 3, 11]


class _FakeCausalLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.values = torch.nn.Parameter(torch.arange(40, dtype=torch.float))

    def forward(self, input_ids, use_cache, return_dict):
        assert not use_cache and return_dict
        return SimpleNamespace(logits=self.values.expand(1, input_ids.shape[1], 40))


class HFAdapterContractTests(unittest.TestCase):
    """Audit normalization and token mapping without downloading model weights."""

    def test_hf_mapping_probability_replay_greedy_and_gradients(self):
        from rollout_plane import hf_model as hf
        model = hf.HFPolicy(_FakeCausalLM(), _FakeTokenizer())
        prompt = make_prompt(9, 7)
        record = hf.sample(model, prompt, 32, 5)
        replay = hf.score(model, prompt, record["token_ids"])
        self.assertTrue(torch.equal(replay.detach(), torch.tensor(record["behavior_logprobs"])))
        self.assertTrue(set(record["token_ids"]).issubset(set(range(32, 40))))
        self.assertEqual(hf.greedy(model, prompt, 32), [39] * 32)
        self.assertEqual(hf.reward(prompt, [39] * 32), 1.0)
        self.assertEqual(hf.target_tokens(make_prompt(10, 6), 4), [39, 32, 33, 34])
        self.assertTrue(torch.allclose(model.next_logprobs([8]).exp().sum(), torch.tensor(1.0)))
        before = model.policy_hash()
        replay.sum().backward()
        with torch.no_grad():
            model.model.values.add_(0.1 * model.model.values.grad)
        self.assertNotEqual(before, model.policy_hash())

    def test_hf_rejects_wrong_tokens_and_tokenizer(self):
        from rollout_plane import hf_model as hf
        model = hf.HFPolicy(_FakeCausalLM(), _FakeTokenizer())
        with self.assertRaises(ValueError):
            hf.reward(make_prompt(9, 3), [3])
        with self.assertRaises(ValueError):
            hf.score(model, make_prompt(9, 3), [40])
        with self.assertRaises(ValueError):
            hf.sample(model, make_prompt(9, 3), 257, 0)
        model.train()
        with self.assertRaises(ValueError):
            hf.greedy(model, make_prompt(9, 3), 2)
        wrong_tokenizer = _FakeTokenizer()
        wrong_tokenizer.encode = lambda *args, **kwargs: [0]
        with self.assertRaises(ValueError):
            hf.HFPolicy(_FakeCausalLM(), wrong_tokenizer)


if __name__ == "__main__":
    unittest.main()

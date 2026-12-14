import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from freeze import PROMPT, select
from grader import evaluate
from run import train
from verify import verify


class TestPilot(unittest.TestCase):
    def test_answer_line(self):
        task = {"answer": "1200"}
        for text in (
            "I got 0.\nFinal answer: 1200",
            "Final answer: $1,200.00. <|im_end|>",
            "Final answer: <1,200>",
            r"Final answer: \boxed{1200}",
            r"Final answer: $$\boxed{1200}$$",
        ):
            with self.subTest(text=text):
                self.assertEqual(evaluate(task, text)["reward"], 1)
        for text in (
            "Final answer: <number>",
            "The answer is 1200",
            "1200",
            "Final answer:\n1200",
            "Final answer: 1200\nCheck my work",
            "Final answer: 1200 or 42",
            "Final answer: 12,00",
            r"Final answer: \boxed{1200}$$",
            r"Final answer: $$\boxed{1200}",
            "Final answer: 1<|im_end|>200",
            "Final answer: 1200 dollars",
        ):
            with self.subTest(text=text):
                self.assertFalse(evaluate(task, text)["valid_format"])
        wrong = evaluate(task, "Final answer: 1280")
        self.assertTrue(wrong["valid_format"])
        self.assertEqual(wrong["reward"], 0)
        self.assertEqual(evaluate({"answer": "-2.5"}, "Final answer: <-2.50>")["reward"], 1)

    def test_train_diagnostic_split(self):
        train_rows = [{"question": f"Question {index}", "answer": "work\n#### 2"}
                      for index in range(35)]
        original = {"train": [{"task_id": "gsm8k-train-0", "prompt": "old\n\nQuestion 99"}],
                    "smoke": [{"task_id": "gsm8k-train-99", "prompt": "old\n\nQUESTION 1"}],
                    "eval": []}
        test_rows = [{"question": "question   2"}]
        learning, diagnostic = select(train_rows, test_rows, original)
        self.assertEqual((len(learning), len(diagnostic)), (24, 8))
        self.assertEqual((learning, diagnostic), select(train_rows, test_rows, original))
        actual = {task["task_id"] for task in learning + diagnostic}
        self.assertEqual(actual, {f"gsm8k-train-{index}" for index in range(3, 35)})
        self.assertTrue(all(task["prompt"].startswith(PROMPT) for task in learning + diagnostic))

    def test_runner_wiring_and_saved_state(self):
        # Exercise the production runner/learner/store with a deterministic CPU policy
        # fixture. The GPU run supplies the actual model and token sampler.
        import torch

        manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
        answers = {task["prompt"]: task["answer"] for task in manifest["train"] + manifest["eval"]}

        class StubPolicy:
            device = "cpu"
            decode_capture_stats = ()

            def __init__(self):
                self.model = torch.nn.Module()
                self.model.lora_test = torch.nn.Parameter(torch.tensor(-1.0))

            def sample_batch(self, prompts, _cap, _seeds):
                logprob = self.model.lora_test.detach().item()
                return [dict(token_ids=[1], behavior_logprobs=[logprob], stop_reason="eos",
                             text=f"Reasoning here.\nFinal answer: <{answers[prompt]}>") for prompt in prompts]

            def score_batch(self, prompts, token_ids):
                return [self.model.lora_test.reshape(1) for _ in prompts]

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "result"
            with patch("scripts.decode_study.make_policy", return_value=StubPolicy()):
                train(Path(directory), out, "cpu")
            summary = verify(out)
            self.assertTrue(summary["timed_update_gate_met"])
            self.assertEqual(summary["accepted_samples"], 24)
            self.assertEqual(summary["train_diagnostic_only"]["correct"], 8)


if __name__ == "__main__":
    unittest.main()

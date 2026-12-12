import copy
import hashlib
import json
from pathlib import Path
import unittest

from rollout_plane.tasks_v2 import evaluate, make_task, validate_taskset


ROOT = Path(__file__).resolve().parents[1]


class SumTasks(unittest.TestCase):
    def test_exact_first_nonempty_line(self):
        task = make_task("sum", 4, 3, 1, "train")
        self.assertEqual(task["prompt"],
                         "Complete each arithmetic sum.\n1 + 2 = 3\n3 + 3 = 6\n2 + 4 = 6\n4 + 3 =")
        self.assertEqual(evaluate(task, "\t\n 7 \n8")["reward"], 1)
        for text in ("", "8\n7", "answer: 7", "7.0", "7 or 8", "7 + 1", "７"):
            with self.subTest(text=text):
                self.assertEqual(evaluate(task, text)["reward"], 0)
        with self.assertRaises(ValueError):
            make_task("sum", 4, 3, 2, "train")

    def test_manifest_preserves_runtime_budget_and_disjoint_splits(self):
        path = ROOT / "configs/sum-a6000.json"
        digest = (ROOT / "docs/sum-a6000/manifest.sha256").read_text().split()[0]
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        cfg = json.loads(path.read_text())
        reference = json.loads((ROOT / "configs/math-v2.json").read_text())
        taskset = cfg.pop("taskset")
        reference.pop("taskset")
        cfg.pop("description")
        reference.pop("description")
        self.assertEqual(cfg, reference)
        validate_taskset(taskset)
        self.assertEqual([task["operands"][:2] for task in taskset["train"]],
                         [[2, 3], [4, 3], [1, 5], [3, 6], [4, 1], [2, 6], [5, 3], [2, 2]])
        self.assertEqual(len(taskset["evaluation"]), 6)
        for a, b in ((3, 2), (2, 1)):
            broken = copy.deepcopy(taskset)
            broken["evaluation"][0] = make_task("sum", a, b, 1, "evaluation")
            with self.assertRaises(ValueError):
                validate_taskset(broken)


if __name__ == "__main__":
    unittest.main()

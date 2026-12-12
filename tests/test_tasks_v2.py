import copy
import unittest

from rollout_plane.tasks_v2 import evaluate, make_task, taskset, validate_taskset


class MathTasks(unittest.TestCase):
    def test_labels_follow_two_step_word_problems(self):
        cases = [("inventory", 7, 3, 4, 14), ("perimeter", 7, 3, 4, 80),
                 ("tickets", 7, 3, 4, 4)]
        for family, a, b, c, answer in cases:
            task = make_task(family, a, b, c, "train")
            self.assertEqual(task["answer"], answer)
            self.assertEqual(evaluate(task, f"Some working.\nFinal answer: {answer}")["reward"], 1)

    def test_wrong_malformed_or_ambiguous_final_lines_do_not_earn_reward(self):
        task = make_task("inventory", 2, 3, 4, "train")
        for text in ("9", "Final answer: 10", "Final answer: 9 or 10",
                     "Final answer: 9\nActually 10", "Final answer: 9e0", "", "x" * 16385):
            self.assertEqual(evaluate(task, text)["reward"], 0)
        self.assertTrue(evaluate(task, "Final answer: 10")["valid_format"])
        self.assertEqual(evaluate(task, "Final answer: +0009")["reward"], 1)

    def test_split_is_frozen_disjoint_and_labels_checked(self):
        tasks = taskset()
        validate_taskset(tasks)
        self.assertEqual(tasks, taskset())
        broken = copy.deepcopy(tasks)
        broken["train"][0]["answer"] += 1
        with self.assertRaises(ValueError):
            validate_taskset(broken)
        broken = copy.deepcopy(tasks)
        broken["evaluation"][0] = broken["train"][0]
        with self.assertRaises(ValueError):
            validate_taskset(broken)


if __name__ == "__main__":
    unittest.main()

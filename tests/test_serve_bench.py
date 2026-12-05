import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from rollout_plane.serve_bench import load_manifest, run


class ServingBenchmarkTests(unittest.TestCase):
    def manifest(self, directory):
        path = Path(directory) / "config.json"
        path.write_text(json.dumps({"seed": 7, "count": 3, "class_means": {"long": 8, "short": 2},
                                    "aging_s": 1e6, "requests": [
                                        {"request_id": "a", "class": "long", "output_budget": 8, "arrival_offset_s": 0},
                                        {"request_id": "b", "class": "short", "output_budget": 2, "arrival_offset_s": 0},
                                        {"request_id": "c", "class": "short", "output_budget": 2, "arrival_offset_s": 0}]}))
        return path

    def test_real_model_matched_workload_order_and_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self.manifest(tmp)
            results = []
            for policy in ("fifo", "length_aging"):
                args = SimpleNamespace(config=str(config), output=str(Path(tmp) / policy),
                                       backend="tiny", device="cpu", policy=policy)
                with contextlib.redirect_stdout(io.StringIO()):
                    result = run(args)
                self.assertEqual(result["metrics"]["failures"], 0)
                self.assertEqual(result["metrics"]["accepted_tokens"], 12)
                self.assertEqual(result["initial_policy_sha256"], result["final_policy_sha256"])
                self.assertTrue(all(t["dispatched_at"] <= t["first_token_at"] <= t["completed_at"]
                                    for t in result["traces"]))
                self.assertEqual(result["metrics"]["prefill_observations"], 0)
                with self.assertRaises(FileExistsError):
                    run(args)
                results.append(result)
            self.assertEqual([r["request_id"] for r in results[0]["traces"]], ["a", "b", "c"])
            self.assertEqual([r["request_id"] for r in results[1]["traces"]], ["b", "c", "a"])
            self.assertEqual(results[0]["manifest_sha256"], results[1]["manifest_sha256"])
            for a in results[0]["samples"]:
                b = next(b for b in results[1]["samples"] if a["request_id"] == b["request_id"])
                self.assertEqual(a["token_ids"], b["token_ids"])
                self.assertEqual(a["behavior_logprobs"], b["behavior_logprobs"])

    def test_manifest_rejects_duplicates_and_count_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.manifest(tmp)
            cfg = json.loads(path.read_text())
            cfg["count"] += 1
            path.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                load_manifest(path)
            cfg["count"] -= 1
            cfg["requests"][1]["request_id"] = "a"
            path.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                load_manifest(path)


if __name__ == "__main__":
    unittest.main()

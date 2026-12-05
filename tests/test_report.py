import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest


spec = importlib.util.spec_from_file_location("matrix_report", Path(__file__).parents[1] / "scripts/report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture(root):
    cfg = {"seeds": [17, 29, 43], "arms": ["sync", "overlap"], "updates": 1,
           "samples_per_update": 2, "short_tokens": 2, "long_tokens": 4, "long_every": 2,
           "behavior_logprob_atol": 1e-5, "evaluation_digits": [0], "evaluation_tasks": [9],
           "evaluation_lengths": [2]}
    evaluation = {"sampled_reward": .5, "greedy_reward": .5, "prompts": 1}
    runtime = {"python": "3.10", "torch": "2.6", "cuda": "12.4", "device": "test GPU",
               "threads_per_process": 1, "backend": "hf", "trainable_parameters": 2, "parameters": 10}
    for seed in report.SEEDS:
        for arm in report.ARMS:
            name = f"train-{seed}-{arm}"
            directory = root / name
            directory.mkdir(parents=True)
            manifest = {"config": cfg, "seed": seed, "arm": arm,
                        "learner_device": "cuda:0", "rollout_device": "cuda:1"}
            checksum = hashlib.sha256(report.canonical(manifest)).hexdigest()
            write(directory / "manifest.json", {"run_id": name, "manifest": manifest, "manifest_sha256": checksum})
            ids = [f"{name}-{i}" for i in range(2)]
            result = {"run_id": name, "manifest_sha256": checksum, "runtime": runtime,
                      "initial_eval": evaluation, "final_eval": evaluation, "final_policy_id": "final",
                      "training_wall_s": 3.0, "run_wall_s": 4.0, "segment_start_update": 0,
                      "accepted_tokens_per_training_s": 2.0, "resumed": False,
                      "history": [{"update": 0, "policy_id": "0:base", "next_policy_id": "final",
                                   "consumed_sample_ids": ids, "compute_window_s": 2.0,
                                   "learner_sample_wait_s": 1.0, "backward_s": .5, "accepted_tokens": 6,
                                   "compute_window_tokens_per_s": 3.0, "reward": .5,
                                   "behavior_logprob_max_abs_error": 0, "version_lag": 0, "drops": 0}]}
            write(directory / "result.json", result)
            db = sqlite3.connect(directory / "rollouts.sqlite")
            db.execute("CREATE TABLE samples(seq INTEGER, sample_id TEXT, run_id TEXT, policy_id TEXT, sample_key TEXT, request TEXT, state TEXT, attempt INTEGER, payload TEXT)")
            db.execute("CREATE TABLE events(sample_id TEXT,kind TEXT)")
            for i, length in enumerate((4, 2)):
                req = {"length": length, "prompt": [8, 9, i, 11], "seed": seed * 100 + i}
                payload = {"token_ids": [32] * length, "behavior_logprobs": [-.5] * length,
                           "prompt": req["prompt"], "seed": req["seed"], "generation_start": 1, "generation_end": 2}
                db.execute("INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?)", (i, ids[i], name, "0:base", f"0:{i}", json.dumps(req), "accepted", 1, json.dumps(payload)))
                db.execute("INSERT INTO events VALUES(?,'accepted')", (ids[i],))
            db.commit()
            db.close()
            make_telemetry(root / (name + "-gpu.jsonl"), 2)
    serving_cfg = {"count": 2, "seed": 7}
    requests = [{"request_id": f"r{i}", "class": "short", "output_budget": 2,
                 "prompt": [8, 9, i, 11], "sample_seed": i} for i in range(2)]
    serving_manifest = {"config": serving_cfg, "resolved_requests": requests, "manifest_sha256": "serving-hash"}
    for repeat in range(3):
        for policy in report.POLICIES:
            name = f"serve-{repeat}-{policy}"
            traces = [{"request_id": f"r{i}", "request_class": "short", "enqueued_at": 0,
                       "dispatched_at": i, "first_token_at": i + .1, "completed_at": i + 1,
                       "output_tokens": 2, "accepted_tokens": 2, "error": None} for i in range(2)]
            samples = [{"request_id": r["request_id"], "prompt": r["prompt"], "sample_seed": r["sample_seed"],
                        "token_ids": [32, 33], "behavior_logprobs": [-.5, -.5], "token_timestamps": [i+.1, i+.9]} for i, r in enumerate(requests)]
            result = {"backend": "hf", "policy": policy, "manifest_sha256": "serving-hash",
                      "initial_policy_sha256": "base", "final_policy_sha256": "base",
                      "runtime": {"device_name": "test GPU"}, "measurement": {"measured_wall_s": 2},
                      "metrics": report.summarize_traces([report.RequestTrace(**trace) for trace in traces]),
                      "traces": traces, "samples": samples}
            write(root / name / "manifest.json", serving_manifest)
            write(root / name / "result.json", result)
            make_telemetry(root / (name + "-gpu.jsonl"), 1)


def make_telemetry(path, count):
    rows = [{"offset_s": offset, "devices": [{"index": i, "name": "test GPU", "memory_mib": 2,
                                              "utilization_pct": 0} for i in range(count)]} for offset in (0, 1)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "input"
        self.output = Path(self.temp.name) / "output"
        fixture(self.root)

    def mutate_result(self, relative, callback):
        path = self.root / relative / "result.json"
        value = json.loads(path.read_text())
        callback(value)
        write(path, value)

    def test_complete_matrix_exports_compact_evidence(self):
        data = report.build(self.root, self.output)
        self.assertEqual(len(data["training"]["runs"]), 6)
        self.assertEqual(len(data["serving"]["runs"]), 6)
        self.assertTrue(all(p["final_policy_equal"] for p in data["training"]["pairs"]))
        self.assertEqual(data["training"]["aggregate"]["sync"]["accepted_tokens"], 18)
        self.assertTrue((self.output / "training-samples.json.gz").is_file())
        self.assertNotIn(str(self.root), (self.output / "results.json").read_text())
        with self.assertRaisesRegex(ValueError, "output exists"):
            report.build(self.root, self.output)

    def test_incomplete_matrix_refused_without_export(self):
        (self.root / "serve-2-length_aging/result.json").unlink()
        with self.assertRaisesRegex(ValueError, "incomplete matrix"):
            report.build(self.root, self.output)
        self.assertFalse(self.output.exists())

    def test_resumed_run_refused(self):
        self.mutate_result("train-17-sync", lambda x: x.update(resumed=True))
        with self.assertRaisesRegex(ValueError, "resumed"):
            report.build(self.root, self.output)

    def test_config_mismatch_refused_even_with_consistent_hash(self):
        path = self.root / "train-17-overlap/manifest.json"
        manifest = json.loads(path.read_text())
        manifest["manifest"]["config"]["learning_rate"] = 99
        checksum = report.digest(report.canonical(manifest["manifest"]))
        manifest["manifest_sha256"] = checksum
        write(path, manifest)
        self.mutate_result("train-17-overlap", lambda x: x.update(manifest_sha256=checksum))
        with self.assertRaisesRegex(ValueError, "manifests/devices differ"):
            report.build(self.root, self.output)

    def test_nonfinite_and_duplicate_acceptance_refused(self):
        self.mutate_result("train-17-sync", lambda x: x.update(training_wall_s=float("nan")))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            report.build(self.root, self.output)
        self.mutate_result("train-17-sync", lambda x: x.update(training_wall_s=3))
        db = sqlite3.connect(self.root / "train-17-sync/rollouts.sqlite")
        db.execute("INSERT INTO events VALUES('duplicate','accepted')")
        db.commit()
        db.close()
        with self.assertRaisesRegex(ValueError, "duplicate/missing acceptance"):
            report.build(self.root, self.output)

    def test_serving_dispatch_cannot_change_samples(self):
        self.mutate_result("serve-0-length_aging", lambda x: x["samples"][0]["token_ids"].__setitem__(0, 39))
        with self.assertRaisesRegex(ValueError, "tokens/probabilities differ"):
            report.build(self.root, self.output)

    def test_final_policy_mismatch_is_reported_not_hidden(self):
        def alter(value):
            value["history"][-1]["next_policy_id"] = "different"
            value["final_policy_id"] = "different"
        self.mutate_result("train-17-overlap", alter)
        data = report.build(self.root, self.output)
        self.assertFalse(data["training"]["pairs"][0]["final_policy_equal"])

    def test_inaccurate_tail_and_nested_cohort_metrics_refused(self):
        path = self.root / "serve-0-fifo/result.json"
        original = json.loads(path.read_text())
        self.assertAlmostEqual(original["metrics"]["ttft_p95_s"], 1.05)
        for nested in (False, True):
            changed = json.loads(json.dumps(original))
            target = changed["metrics"]["cohorts"]["short"] if nested else changed["metrics"]
            target["ttft_p95_s"] = 1.1
            write(path, changed)
            with self.assertRaisesRegex(ValueError, "metrics differ from recomputed"):
                report.build(self.root, self.output)
        write(path, original)
        original["metrics"]["cohorts"]["short"]["ttft_p95_s"] += 1e-10
        write(path, original)
        report.build(self.root, self.output)

    def test_training_hardware_cannot_change_between_seeds(self):
        for arm in report.ARMS:
            path = self.root / f"train-29-{arm}-gpu.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                for device in row["devices"]:
                    device["index"] += 2
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        with self.assertRaisesRegex(ValueError, "training physical GPUs differ across matrix"):
            report.build(self.root, self.output)

    def test_serving_hardware_cannot_change_between_repeats(self):
        for policy in report.POLICIES:
            path = self.root / f"serve-1-{policy}-gpu.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                row["devices"][0]["index"] = 2
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
        with self.assertRaisesRegex(ValueError, "serving physical GPU differs across matrix"):
            report.build(self.root, self.output)

    def test_script_launch_from_different_working_directory(self):
        result = subprocess.run([sys.executable, str(Path(report.__file__).resolve()),
                                 "--results", str(self.root), "--output", str(self.output)],
                                cwd=self.temp.name, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()

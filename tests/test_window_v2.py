"""Real CPU multi-process rollout/optimizer/recovery integration contracts.

Constant unit reward tests verify objective plumbing on actual policy samples;
they are not word-math quality results and never force trajectory token IDs.
"""
from copy import deepcopy
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from rollout_plane.store import Store
from rollout_plane.text_policy_v2 import make_policy
from rollout_plane.window_v2 import LearnerRestartRequired, run, tensor_bytes_sha256
from rollout_plane import window_v2


ROOT = Path(__file__).resolve().parents[1]


def unit_reward(task, text):
    return {"reward": 1.0, "valid_format": False, "prediction": None}


def isolated_leader_with_descendant(connection):
    os.setsid()
    child = subprocess.Popen(
        [sys.executable, "-c", "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    connection.send(child.pid)
    connection.close()
    os._exit(0)


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = json.loads((ROOT / 'configs/math-v2.json').read_text())
        self.manifest.update(updates=1, timeout_seconds=30, lease_seconds=2)
        self.manifest['taskset']['evaluation'] = self.manifest['taskset']['evaluation'][:1]
        self.manifest['evaluation_max_new_tokens'] = 2
        self.manifest_path = self.root / 'manifest.json'
        self.manifest_path.write_text(json.dumps(self.manifest))

    def tearDown(self):
        self.temp.cleanup()

    def assert_accepted_once(self, out, expected=4):
        with Store(out / 'rollouts.sqlite', capacity=4, lease_seconds=2) as store:
            accepted = [r['sample_id'] for r in store.events() if r['kind'] == 'accepted']
            self.assertEqual(len(accepted), expected)
            self.assertEqual(len(set(accepted)), expected)
            for sid in accepted:
                record = store.get(sid)
                self.assertNotIn('answer', record['request'])
                self.assertEqual(record['state'], 'accepted')

    def assert_optimizer_equal(self, left, right):
        a = torch.load(left / "checkpoint.pt", weights_only=False)["optimizer"]
        b = torch.load(right / "checkpoint.pt", weights_only=False)["optimizer"]
        self.assertEqual(a["param_groups"], b["param_groups"])
        self.assertEqual(set(a["state"]), set(b["state"]))
        for parameter in a["state"]:
            for key, value in a["state"][parameter].items():
                self.assertTrue(torch.equal(value, b["state"][parameter][key]))

    def test_genuine_sampled_unit_reward_updates_are_bit_exact_across_arms(self):
        self.manifest["updates"] = 2
        initial = make_policy('tiny', 17)
        initial_hash = tensor_bytes_sha256(initial.state_dict())
        with patch('rollout_plane.window_v2.evaluate', side_effect=unit_reward):
            sync = run(self.manifest, self.root / 'sync', 'sync')
            overlap = run(self.manifest, self.root / 'overlap', 'overlap')
        self.assertNotEqual(initial_hash, sync['final_parameter_bytes_sha256'])
        self.assertEqual(sync['final_parameter_bytes_sha256'], overlap['final_parameter_bytes_sha256'])
        self.assertEqual(sync['final_policy_hash'], overlap['final_policy_hash'])
        self.assertEqual(sync['logical_id'], overlap['logical_id'])
        for result in (sync, overlap):
            self.assertEqual(len(result["history"]), 2)
            first, second = result["history"]
            first_hash = first["policy_id"].split(":", 1)[1]
            second_hash = second["policy_id"].split(":", 1)[1]
            self.assertNotEqual(first_hash, second_hash)
            self.assertEqual(first["next_policy_hash"], second_hash)
            for window in result["history"]:
                ready = [event for event in window["worker_events"] if event["kind"] == "ready"]
                self.assertEqual(len(ready), 2)
                self.assertTrue(all(event["policy_id"] == window["policy_id"] for event in ready))
        for left, right in zip(sync['history'], overlap['history']):
            self.assertEqual(left['consumed_sample_ids'], right['consumed_sample_ids'])
            self.assertEqual(left['samples_per_update'], 4)
            self.assertEqual(left['version_lag'], 0)
            self.assertLessEqual(left['behavior_logprob_max_abs_error'], 1e-5)
            self.assertEqual([s['ordinal'] for s in left['samples']], [0, 1, 2, 3])
            for a, b in zip(left['samples'], right['samples']):
                self.assertEqual(a['token_ids'], b['token_ids'])
                self.assertEqual(a['behavior_logprobs'], b['behavior_logprobs'])
                self.assertLessEqual(len(a['token_ids']), a['max_new_tokens'])
            self.assertEqual([s['max_new_tokens'] for s in left['samples']], [8, 16, 32, 48])
        self.assert_accepted_once(self.root / 'sync', expected=8)
        self.assert_accepted_once(self.root / 'overlap', expected=8)
        self.assertGreater(sync['history'][0]['checkpoint_s'], 0)
        # The actual runtime contracts use naturally sampled EOS/length stops.
        self.assertTrue(all(s['stop_reason'] in ('eos', 'length')
                            for s in sync['history'][0]['samples']))
        self.assertTrue((self.root / 'sync/window-0000.json').exists())
        self.assert_optimizer_equal(self.root / "sync", self.root / "overlap")
        checkpoint_hashes = []
        for name in ("sync", "overlap"):
            checkpoint = torch.load(self.root / name / "checkpoint.pt", weights_only=False)
            self.assertEqual(checkpoint["next_update"], 2)
            self.assertTrue(all(state["step"].item() == 2 for state in checkpoint["optimizer"]["state"].values()))
            checkpoint_hashes.append(tensor_bytes_sha256(checkpoint["model"]))
        self.assertEqual(checkpoint_hashes[0], checkpoint_hashes[1])
        self.assertEqual(checkpoint_hashes[0], sync["final_parameter_bytes_sha256"])
        self.assertGreater(sync["model_load_s"], 0)
        self.assertGreater(sync["initial_eval_s"], 0)
        self.assertGreater(sync["final_eval_s"], 0)
        self.assertEqual(len(sync["source_sha256"]), 7)
        for row in sync["history"][0]["samples"]:
            self.assertEqual(row["generation_segment_id"], row["backward_segment_id"])
        with patch("rollout_plane.window_v2._source_hashes", return_value={"changed": "abc"}):
            with self.assertRaises(ValueError):
                run(self.manifest, self.root / "sync", "sync", resume=True)
        with patch("rollout_plane.window_v2._runtime_fingerprint", return_value={"changed": True}):
            with self.assertRaises(ValueError):
                run(self.manifest, self.root / "sync", "sync", resume=True)

    def test_actual_worker_sigkill_after_staging_recovers_without_duplicate(self):
        with patch('rollout_plane.window_v2.evaluate', side_effect=unit_reward):
            clean = run(self.manifest, self.root / 'clean', 'overlap')
            fault = run(self.manifest, self.root / 'fault', 'overlap', scenario='worker-death')
        row = fault['history'][0]
        self.assertEqual(row['worker_faults_injected'], 1)
        self.assertEqual(row['worker_restarts'], 1)
        events = row['worker_events']
        killed = [e for e in events if e['kind'] == 'killed_after_stage']
        self.assertEqual(killed[0]['exitcode'], -signal.SIGKILL)
        self.assertEqual(killed[0]['boundary'], 'durable_complete_before_ack')
        self.assertTrue(any(e['kind'] == 'restarted' for e in events))
        self.assertTrue(all(s['attempt'] == 1 for s in row['samples']))
        self.assertEqual(clean['final_parameter_bytes_sha256'], fault['final_parameter_bytes_sha256'])
        self.assertEqual([s['token_ids'] for s in clean['history'][0]['samples']],
                         [s['token_ids'] for s in row['samples']])
        self.assert_accepted_once(self.root / 'fault')

    def test_nonzero_gradient_prefix_replays_from_previous_optimizer_barrier(self):
        out = self.root / 'restart'
        with patch('rollout_plane.window_v2.evaluate', side_effect=unit_reward):
            reference = run(self.manifest, self.root / 'reference', 'overlap')
            with self.assertRaises(LearnerRestartRequired):
                run(self.manifest, out, 'overlap', scenario='learner-restart')
            checkpoint = torch.load(out / 'checkpoint.pt', weights_only=False)
            self.assertEqual(checkpoint['next_update'], 0)
            self.assertEqual(checkpoint['optimizer']['state'], {})
            recovered = run(self.manifest, out, 'overlap', scenario='learner-restart', resume=True)
        self.assertEqual(reference['final_parameter_bytes_sha256'], recovered['final_parameter_bytes_sha256'])
        self.assertEqual(reference['final_policy_hash'], recovered['final_policy_hash'])
        self.assertEqual(sum(not s['newly_accepted_this_segment'] for s in recovered['history'][0]['samples']), 3)
        self.assert_accepted_once(out)
        self.assert_optimizer_equal(self.root / "reference", out)
        self.assertEqual(recovered["initial_eval_s_this_segment"], 0)
        self.assertTrue(all(s["generation_segment_id"] != s["backward_segment_id"]
                            for s in recovered["history"][0]["samples"]))

    @unittest.skipUnless(hasattr(signal, 'SIGKILL'), 'requires POSIX process death')
    def test_cli_owned_learner_process_dies_and_resumes_real_math_reward(self):
        out = self.root / 'cli-restart'
        command = [sys.executable, '-m', 'rollout_plane.window_v2',
                   '--manifest', str(self.manifest_path), '--output', str(out),
                   '--arm', 'overlap', '--scenario', 'learner-restart']
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, -signal.SIGKILL, result.stderr)
        checkpoint = torch.load(out / 'checkpoint.pt', weights_only=False)
        self.assertEqual(checkpoint['next_update'], 0)
        resumed = subprocess.run(command + ['--resume'], cwd=ROOT, capture_output=True,
                                 text=True, timeout=45)
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        evidence = json.loads((out / 'result.json').read_text())
        self.assertTrue(evidence['resumed'])
        self.assertEqual(evidence['durable_accepted_samples'], 4)
        self.assertEqual(evidence['final_eval']['tasks'], 1)
        self.assert_accepted_once(out)

    def test_corrupted_durable_text_is_rejected_before_reward_and_commit(self):
        original = window_v2._Workers.pump
        touched = []
        def corrupt(supervisor):
            original(supervisor)
            if touched:
                return
            row = supervisor.store.db.execute("SELECT sample_id,payload FROM samples WHERE state='completed' ORDER BY seq LIMIT 1").fetchone()
            if row:
                payload = json.loads(row["payload"])
                payload["text"] += "forged reward-bearing text"
                supervisor.store.db.execute("UPDATE samples SET payload=? WHERE sample_id=?",
                                            (json.dumps(payload), row["sample_id"]))
                touched.append(row["sample_id"])
        out = self.root / "corrupted"
        with patch.object(window_v2._Workers, "pump", corrupt):
            with self.assertRaises(ValueError):
                run(self.manifest, out, "sync")
        self.assertTrue(touched)
        checkpoint = torch.load(out / "checkpoint.pt", weights_only=False)
        self.assertEqual(checkpoint["next_update"], 0)
        self.assertFalse(any(child.is_alive() for child in mp.active_children()))

    def test_cpu_runtime_fingerprint_avoids_gpu_queries_and_raw_host_identity(self):
        with patch.object(window_v2, "_cuda_device_fingerprints") as devices, \
                patch.object(torch.backends.cudnn, "version") as cudnn, \
                patch.object(subprocess, "run") as process:
            fingerprint = window_v2._runtime_fingerprint("cpu", ("cpu", "cpu"))
        devices.assert_not_called()
        cudnn.assert_not_called()
        process.assert_not_called()
        self.assertEqual(set(fingerprint["packages"]), {"torch", "numpy", "transformers", "peft"})
        self.assertEqual(fingerprint["cuda_devices"], {})
        self.assertEqual(set(fingerprint["cpu_platform"]), {"system", "machine", "processor"})
        self.assertNotIn("hostname", json.dumps(fingerprint))
        with patch.object(window_v2, "_cuda_device_fingerprints", side_effect=RuntimeError("unverified")):
            with self.assertRaises(RuntimeError):
                window_v2._runtime_fingerprint("cuda:0", ("cpu", "cpu"))

    def test_mocked_cuda_fingerprint_matches_uuid_and_refuses_ambiguity(self):
        selected = "GPU-22222222-2222-2222-2222-222222222222"
        other = "GPU-11111111-1111-1111-1111-111111111111"
        properties = SimpleNamespace(uuid=selected, name="Test GPU", major=7, minor=5,
                                     total_memory=1024 * 1024 * 1024)
        stdout = f"{other}, Other device, 2048, 8.0, 545.23.08\n{selected}, Test GPU, 1024, 7.5, 545.23.08\n"
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "get_device_properties", return_value=properties), \
                patch.object(subprocess, "run", return_value=SimpleNamespace(stdout=stdout)):
            value = window_v2._cuda_device_fingerprints(["cuda:1"])
            self.assertEqual(value["cuda:1"]["name"], "Test GPU")
            self.assertEqual(value["cuda:1"]["compute_capability"], [7, 5])
            self.assertNotIn(selected, json.dumps(value))
            self.assertNotIn(other, json.dumps(value))
            self.assertNotIn("Other device", json.dumps(value))
            properties.uuid = None
            with self.assertRaises(RuntimeError):
                window_v2._cuda_device_fingerprints(["cuda:1"])

    @unittest.skipUnless(hasattr(os, 'setsid'), 'requires POSIX process groups')
    def test_known_isolated_group_is_cleaned_after_leader_exit(self):
        context = mp.get_context("spawn")
        receiver, sender = context.Pipe(duplex=False)
        leader = context.Process(target=isolated_leader_with_descendant, args=(sender,))
        leader.start()
        sender.close()
        child_pid = None
        try:
            self.assertTrue(receiver.poll(15))
            child_pid = receiver.recv()
            leader.join(timeout=15)
            self.assertEqual(leader.exitcode, 0)
            os.kill(child_pid, 0)
            window_v2._Workers._signal(leader, signal.SIGKILL, isolated=True)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                status = subprocess.run(["ps", "-p", str(child_pid), "-o", "stat="],
                                        capture_output=True, text=True, check=False).stdout.strip()
                if not status or status.startswith("Z"):
                    break
                time.sleep(.02)
            else:
                self.fail("owned descendant survived isolated group cleanup")
        finally:
            window_v2._Workers._signal(leader, signal.SIGKILL, isolated=True)
            leader.join(timeout=5)
            receiver.close()

    @unittest.skipUnless(hasattr(os, 'setsid'), 'requires POSIX process groups')
    def test_cli_sigterm_unwinds_and_cleans_owned_worker_groups(self):
        manifest = deepcopy(self.manifest)
        manifest['stragglers'] = [{'update': 0, 'ordinal': i, 'delay_s': 30} for i in range(4)]
        manifest['lease_seconds'] = 60
        path = self.root / 'term-manifest.json'
        path.write_text(json.dumps(manifest))
        out = self.root / 'term'
        command = [sys.executable, '-m', 'rollout_plane.window_v2', '--manifest', str(path),
                   '--output', str(out), '--arm', 'overlap']
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        groups = []
        try:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                events_path = out / 'worker-events.jsonl'
                if events_path.exists():
                    events = [json.loads(line) for line in events_path.read_text().splitlines()]
                    if len({e['worker'] for e in events if e['kind'] == 'ready'}) == 2:
                        break
                if process.poll() is not None:
                    self.fail('learner exited before worker readiness')
                time.sleep(.02)
            else:
                self.fail('workers did not become ready for SIGTERM test')
            snapshot = subprocess.run(['ps', '-axo', 'pid=,ppid=,pgid='], capture_output=True,
                                      text=True, check=True).stdout
            for line in snapshot.splitlines():
                pid, parent_pid, pgid = map(int, line.split())
                if parent_pid == process.pid and pgid == pid:
                    groups.append(pgid)
            self.assertEqual(len(groups), 2)
            process.terminate()
            stdout, stderr = process.communicate(timeout=15)
            self.assertEqual(process.returncode, 130, stderr)
            for group in groups:
                with self.assertRaises(ProcessLookupError):
                    os.killpg(group, 0)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=5)
            for group in groups:
                try:
                    os.killpg(group, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def test_invalid_contracts_reject_before_output_creation(self):
        mutations = []
        bad = deepcopy(self.manifest)
        bad['queue_capacity'] = 3
        mutations.append(bad)
        bad = deepcopy(self.manifest)
        bad['taskset']['train'][0]['answer'] += 1
        mutations.append(bad)
        for i, manifest in enumerate(mutations):
            out = self.root / f'invalid-{i}'
            with self.assertRaises(ValueError):
                run(manifest, out, 'sync')
            self.assertFalse(out.exists())
        with self.assertRaises(ValueError):
            run(self.manifest, self.root / 'invalid-devices', 'sync', rollout_devices=('cpu',))


if __name__ == '__main__':
    unittest.main()

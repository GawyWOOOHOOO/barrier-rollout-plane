"""CPU contract tests, including actual SIGKILL of owned spawned workers."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import signal
import tempfile
import threading
import unittest

from rollout_plane.store import ContractError, QueueFull, StaleLease, Store, sample_id_for


PAYLOAD = {"token_ids": [17, 5], "behavior_logprobs": [-0.2, -1.5], "reward": 1.0}


def killed_worker(path, durable, channel):
    # Each spawned process has a distinct SQLite connection.
    with Store(path, capacity=2, lease_seconds=1) as store:
        lease = store.claim("owned-fault-worker", "run", "policy", now=10)
        generated = dict(PAYLOAD)
        if durable:
            store.complete(lease, generated, now=10.1)
        channel.send((lease, generated))
        channel.close()
        # No caller receives a successful complete/accept acknowledgement.
        os.kill(os.getpid(), signal.SIGKILL)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "plane.sqlite3"
        self.store = Store(self.path, capacity=2, lease_seconds=1)
        self.store.register_run("run", {"seed": 7})
        self.store.register_policy("run", "policy", {"weights_sha256": "abc"})

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def enqueue(self, key="0", priority=0):
        return self.store.enqueue("run", "policy", key, {"prompt": "1+1="}, priority)

    def test_immutable_run_policy_and_deterministic_sample(self):
        self.store.register_run("run", {"seed": 7})
        self.store.register_policy("run", "policy", {"weights_sha256": "abc"})
        for fn in [lambda: self.store.register_run("run", {"seed": 8}),
                   lambda: self.store.register_policy("run", "policy", {"weights_sha256": "def"}),
                   lambda: self.store.register_policy("unknown", "policy", {})]:
            with self.assertRaises(ContractError):
                fn()
        sid = self.enqueue()
        self.assertEqual(sid, sample_id_for("run", "policy", "0"))
        self.assertEqual(sid, self.enqueue())
        with self.assertRaises(ContractError):
            self.store.enqueue("run", "policy", "0", {"prompt": "changed"})
        with self.assertRaises(ContractError):
            self.store.enqueue("run", "unknown", "0", {})

    def test_bound_includes_leased_and_completed_then_releases_on_accept(self):
        sid = self.enqueue()
        self.enqueue("1")
        lease = self.store.claim("worker", "run", "policy", now=10)
        self.store.complete(lease, PAYLOAD, now=10.1)
        with self.assertRaises(QueueFull):
            self.enqueue("2")
        self.assertTrue(self.store.accept(sid, "run", "policy"))
        self.enqueue("2")
        with self.assertRaises(ContractError):
            Store(self.path, capacity=3)

    def test_fifo_and_explicit_priority(self):
        a, b = self.enqueue("a", 10), self.enqueue("b", 1)
        self.assertEqual(b, self.store.claim("worker", "run", "policy", now=10).sample_id)
        self.assertEqual(a, self.store.claim("worker", "run", "policy", now=10).sample_id)
        self.assertIsNone(self.store.claim("other", "run", "policy", now=10))

    def test_concurrent_connections_claim_and_accept_once(self):
        sid = self.enqueue()
        barrier = threading.Barrier(4)

        def claim(i):
            with Store(self.path, capacity=2, lease_seconds=1) as store:
                barrier.wait(timeout=10)
                return store.claim(str(i), "run", "policy", now=10)

        with ThreadPoolExecutor(max_workers=4) as pool:
            leases = list(pool.map(claim, range(4)))
        winner = [lease for lease in leases if lease is not None]
        self.assertEqual(len(winner), 1)
        self.store.complete(winner[0], PAYLOAD, now=10.1)

        def accept(_):
            with Store(self.path, capacity=2, lease_seconds=1) as store:
                barrier.wait(timeout=10)
                return store.accept(sid, "run", "policy")

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(sum(pool.map(accept, range(4))), 1)
        self.assertEqual(1, sum(e["kind"] == "accepted" for e in self.store.events()))

    def test_expired_lease_and_late_duplicate_are_fenced(self):
        self.enqueue()
        old = self.store.claim("worker", "run", "policy", now=10)
        with self.assertRaises(StaleLease):
            self.store.complete(old, PAYLOAD, now=11)
        new = self.store.claim("replacement", "run", "policy", now=11)
        self.assertEqual(old.sample_id, new.sample_id)
        self.assertNotEqual(old.token, new.token)
        self.assertEqual(new.attempt, 2)
        with self.assertRaises(StaleLease):
            self.store.complete(old, PAYLOAD, now=11.1)
        self.assertTrue(self.store.complete(new, PAYLOAD, now=11.1))
        self.assertFalse(self.store.complete(new, PAYLOAD, now=999))
        with self.assertRaises(ContractError):
            self.store.complete(new, dict(PAYLOAD, reward=0), now=999)

    def test_exact_policy_admission_and_stale_ids(self):
        sid = self.enqueue()
        lease = self.store.claim("worker", "run", "policy", now=10)
        for bad in [replace(lease, run_id="other"), replace(lease, policy_id="new"),
                    replace(lease, sample_id="missing"), replace(lease, token="stale")]:
            with self.assertRaises(StaleLease):
                self.store.complete(bad, PAYLOAD, now=10.1)
        with self.assertRaises(ContractError):
            self.store.accept(sid, "run", "policy")
        self.store.complete(lease, PAYLOAD, now=10.1)
        for args in [(sid, "other", "policy"), (sid, "run", "new"), ("missing", "run", "policy")]:
            with self.assertRaises(ContractError):
                self.store.accept(*args)
        self.assertTrue(self.store.accept(sid, "run", "policy"))
        self.assertFalse(self.store.accept(sid, "run", "policy"))
        self.assertEqual(1, sum(e["kind"] == "accepted" for e in self.store.events()))

    def test_reject_invalid_behavior_evidence(self):
        self.enqueue()
        lease = self.store.claim("worker", "run", "policy", now=10)
        invalid = [{}, {"token_ids": [], "behavior_logprobs": []},
                   dict(PAYLOAD, behavior_logprobs=[-1]), dict(PAYLOAD, token_ids=[True, 5]),
                   dict(PAYLOAD, behavior_logprobs=[float("nan"), -1]),
                   dict(PAYLOAD, behavior_logprobs=[0.1, -1])]
        for payload in invalid:
            with self.assertRaises(ContractError):
                self.store.complete(lease, payload, now=10.1)

    def run_kill(self, durable):
        sid = self.enqueue()
        context = mp.get_context("spawn")
        receiver, sender = context.Pipe(duplex=False)
        worker = context.Process(target=killed_worker, args=(str(self.path), durable, sender))
        worker.start()
        sender.close()
        try:
            self.assertTrue(receiver.poll(15), "worker did not reach fault boundary")
            lease, payload = receiver.recv()
            worker.join(15)
            self.assertEqual(worker.exitcode, -signal.SIGKILL)
        finally:
            if worker.is_alive():
                worker.kill()
                worker.join()
            receiver.close()
        # Simulate coordinator restart: discard its connection and reopen journal.
        self.store.close()
        self.store = Store(self.path, capacity=2, lease_seconds=1)
        return sid, lease, payload

    @unittest.skipUnless(hasattr(signal, "SIGKILL"), "requires POSIX process kill")
    def test_process_death_after_generation_before_durable_completion_retries(self):
        sid, old, payload = self.run_kill(durable=False)
        self.assertEqual("leased", self.store.get(sid)["state"])
        replacement = self.store.claim("replacement", "run", "policy", now=12)
        with self.assertRaises(StaleLease):
            self.store.complete(old, payload, now=12.1)
        self.store.complete(replacement, payload, now=12.1)
        self.assertTrue(self.store.accept(sid, "run", "policy"))
        self.assertEqual(2, self.store.get(sid)["attempt"])
        self.assertEqual(["enqueued", "leased", "lease_expired", "leased", "completed", "accepted"],
                         [e["kind"] for e in self.store.events() if e["sample_id"] == sid])

    @unittest.skipUnless(hasattr(signal, "SIGKILL"), "requires POSIX process kill")
    def test_process_death_after_durable_completion_before_confirmation_recovers(self):
        sid, lease, payload = self.run_kill(durable=True)
        self.assertEqual("completed", self.store.get(sid)["state"])
        self.assertEqual(payload, self.store.get(sid)["payload"])
        self.assertIsNone(self.store.claim("replacement", "run", "policy", now=12))
        self.assertFalse(self.store.complete(lease, payload, now=12))
        self.assertTrue(self.store.accept(sid, "run", "policy"))
        self.assertFalse(self.store.accept(sid, "run", "policy"))
        self.assertEqual(["enqueued", "leased", "completed", "accepted"],
                         [e["kind"] for e in self.store.events() if e["sample_id"] == sid])


if __name__ == "__main__":
    unittest.main()

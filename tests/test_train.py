"""Exercise real learner checkpoint replay, not just store state transitions."""
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest


class LearnerRecoveryTests(unittest.TestCase):
    def test_worker_death_then_resume_matches_uninterrupted_policy(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = json.loads(Path("configs/experiment.json").read_text())
            cfg.update(updates=1, samples_per_update=4, queue_capacity=4)
            config = Path(td) / "config.json"
            config.write_text(json.dumps(cfg))
            def execute(name, *extra):
                return subprocess.run([sys.executable, "-m", "rollout_plane.train",
                                       "--output", str(Path(td) / name), "--config", str(config),
                                       "--seed", "17", *extra], stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True, timeout=60)
            fault = execute("recovered", "--fault-after-completion", "1")
            self.assertNotEqual(fault.returncode, 0)
            db = sqlite3.connect(Path(td) / "recovered" / "rollouts.sqlite")
            self.assertEqual(db.execute("SELECT count(*) FROM samples WHERE state='completed'").fetchone()[0], 1)
            self.assertEqual(db.execute("SELECT count(*) FROM events WHERE kind='accepted'").fetchone()[0], 0)
            recovered = execute("recovered", "--resume")
            self.assertEqual(recovered.returncode, 0, recovered.stderr)
            normal = execute("normal")
            self.assertEqual(normal.returncode, 0, normal.stderr)
            a = json.loads((Path(td) / "recovered/result.json").read_text())
            b = json.loads((Path(td) / "normal/result.json").read_text())
            self.assertEqual(a["final_policy_id"], b["final_policy_id"])
            self.assertEqual(a["final_eval"], b["final_eval"])
            self.assertEqual(db.execute("SELECT count(*) FROM events WHERE kind='accepted'").fetchone()[0], 4)
            self.assertEqual(db.execute("SELECT count(*) FROM samples").fetchone()[0], 4)
            db.close()


if __name__ == "__main__":
    unittest.main()

"""Use fake NVML output to test real process-group cleanup without a GPU."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


class GuardTests(unittest.TestCase):
    def setup_fake(self, root, busy=False):
        exe = root / "nvidia-smi"
        exe.write_text('#!/usr/bin/env python3\nimport sys\n'
                       'if any("query-gpu=" in s for s in sys.argv): print("0, Test GPU, 2, 0")\n'
                       f'elif any("query-compute-apps=" in s for s in sys.argv): print({"123" if busy else ""!r}, end="")\n')
        exe.chmod(0o755)
        return dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"])

    def test_term_cleans_owned_worker_and_descendant(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env = self.setup_fake(root)
            marker = root / "pids.json"
            code = ('import subprocess,sys,time,os,json; '
                    'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(60)"]); '
                    f'open({str(marker)!r},"w").write(json.dumps([os.getpid(),p.pid])); time.sleep(60)')
            proc = subprocess.Popen([sys.executable, "-m", "rollout_plane.gpu_guard", "--gpus", "0",
                                     "--telemetry", str(root / "telemetry.jsonl"), "--",
                                     sys.executable, "-c", code], env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            pids = []
            try:
                deadline = time.monotonic() + 10
                while not marker.exists() and proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(marker.exists())
                pids = json.loads(marker.read_text())
                proc.terminate()
                proc.communicate(timeout=15)
                self.assertNotEqual(proc.returncode, 0)
                for pid in pids:
                    state = subprocess.run(["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True).stdout.strip()
                    self.assertTrue(not state or state.startswith("Z"), state)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()
                for pid in pids:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def test_existing_telemetry_never_launches_work(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            telemetry = root / "existing.jsonl"
            telemetry.write_text("retained evidence")
            marker = root / "started"
            proc = subprocess.run([sys.executable, "-m", "rollout_plane.gpu_guard", "--gpus", "0",
                                   "--telemetry", str(telemetry), "--", sys.executable, "-c",
                                   f'open({str(marker)!r},"w").write("started")'],
                                  env=self.setup_fake(root), capture_output=True, timeout=15)
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(marker.exists())
            self.assertEqual(telemetry.read_text(), "retained evidence")


if __name__ == "__main__":
    unittest.main()

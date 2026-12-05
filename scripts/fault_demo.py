"""Persist a reproducible actual-worker SIGKILL and exact learner replay audit."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--config", default="configs/experiment.json")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    base = [sys.executable, "-m", "rollout_plane.train", "--config", args.config,
            "--updates", "1", "--seed", "5", "--learner-device", args.device,
            "--rollout-device", args.device]
    def launch(name, extra):
        result = subprocess.run([*base, "--output", str(root / name), *extra],
                                capture_output=True, text=True, timeout=600)
        (root / f"{name}-{'resume' if '--resume' in extra else 'start'}.log").write_text(result.stdout + result.stderr)
        return result
    failed = launch("recovered", ["--fault-after-completion", "1"])
    if failed.returncode == 0 or "-9" not in failed.stderr:
        raise RuntimeError("expected actual owned worker SIGKILL (-9)")
    db = sqlite3.connect(root / "recovered/rollouts.sqlite")
    before = db.execute("SELECT sample_id,state,attempt,payload FROM samples ORDER BY seq").fetchall()
    if sum(r[1] == "completed" for r in before) != 1:
        raise RuntimeError("expected one durable unconfirmed sample")
    if launch("recovered", ["--resume"]).returncode or launch("uninterrupted", []).returncode:
        raise RuntimeError("replay comparison failed; inspect private logs")
    recovered = json.loads((root / "recovered/result.json").read_text())
    normal = json.loads((root / "uninterrupted/result.json").read_text())
    events = [{"seq": r[0], "kind": r[1], "sample_id": r[2], "detail": json.loads(r[3])}
              for r in db.execute("SELECT seq,kind,sample_id,detail FROM events ORDER BY seq")]
    accepted = [r["sample_id"] for r in events if r["kind"] == "accepted"]
    expected = recovered["history"][0]["consumed_sample_ids"]
    if sorted(accepted) != sorted(expected) or len(accepted) != len(set(accepted)):
        raise RuntimeError("duplicate or missing sample acceptance")
    if recovered["final_policy_id"] != normal["final_policy_id"] or recovered["final_eval"] != normal["final_eval"]:
        raise RuntimeError("recovered learner differs from uninterrupted run")
    completed = next(r for r in before if r[1] == "completed")
    after = db.execute("SELECT payload,attempt FROM samples WHERE sample_id=?", (completed[0],)).fetchone()
    if completed[3] != after[0] or completed[2] != after[1]:
        raise RuntimeError("durable evidence was regenerated")
    summary = {"schema": 1, "fault": "actual owned worker SIGKILL after durable completion, before coordinator confirmation",
               "runtime": recovered["runtime"], "pre_confirmation_sample_id": completed[0],
               "payload_sha256": hashlib.sha256(completed[3].encode()).hexdigest(),
               "original_attempt_retained": after[1], "acceptance_events": len(accepted),
               "unique_acceptances": len(set(accepted)), "same_final_policy": True,
               "same_final_evaluation": True, "final_policy_id": normal["final_policy_id"],
               "events": events}
    (root / "fault-summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "events"}))
    db.close()


if __name__ == "__main__":
    main()

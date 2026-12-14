"""Verify guarded decode evidence from a fresh unpack using the standard library."""
import hashlib
import json
from pathlib import Path
import sys

from check_durable import check

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"audit-source"))
from audit_decode import read, smoke, study


def supplemental(cases, manifest):
    output = []
    for seed in manifest["seeds"]:
        baseline, graph = [read(cases/f"{seed}-{arm}"/"result.json") for arm in ("dynamic", "graph")]
        eval_drift = []
        for left, right in zip(baseline["evaluation"],graph["evaluation"],strict=True):
            assert {k:v for k,v in left.items() if k!="behavior_logprobs"} == {
                k:v for k,v in right.items() if k!="behavior_logprobs"}
            eval_drift.extend(abs(a-b) for a,b in zip(left["behavior_logprobs"],right["behavior_logprobs"],strict=True))
        output.append({"seed":seed,"evaluation_exact_answers":sum(r["reward"]==1 for r in graph["evaluation"]),
                       "evaluation_count":len(graph["evaluation"]),
                       "evaluation_max_abs_logprob_drift":max(eval_drift)})
    return output


def verify():
    files = {}
    for line in (ROOT/"sha256sums.txt").read_text().splitlines():
        sha, name = line.split("  ",1)
        path = (ROOT/name).resolve()
        assert path.is_relative_to(ROOT) and name not in files
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, name
        files[name] = sha
    assert set(files) == {str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file()
                          and p.name!="sha256sums.txt" and "__pycache__" not in p.parts}
    m = read(ROOT/"manifest.json")
    evidence = read(ROOT/"release.json")
    raw = ROOT/"raw"
    smoke_dir, study_dir = (raw/row["run"] for row in evidence)
    assert smoke(smoke_dir,m) == read(ROOT/"smoke-gate.json")
    assert study(study_dir,m,read(ROOT/"smoke-gate.json")) == read(ROOT/"metrics.json")
    assert supplemental(study_dir,m) == read(ROOT/"eval-output-parity.json")
    check(study_dir, ROOT/"manifest.json",ROOT/"saved-state.json")
    for row, phase in zip(evidence,("smoke","study"),strict=True):
        status=read(raw/f"decode-{phase}-status.json")
        assert status["run"]==row["run"] and status["stage"]=="complete" and status["exitcode"]==0
        assert status["indices"]==str(row["gpu"]) and row["handles_exited"] and row["memory_mib"]==2
        frames=[json.loads(line) for line in (raw/(row["run"]+"-gpu.jsonl")).read_text().splitlines()]
        assert len(frames)>1 and all([v["index"] for v in f["devices"]]==[row["gpu"]] for f in frames)
        assert frames[-1]["offset_s"] <= {"smoke":240,"study":1200}[phase]
    print("verified both guarded blocks, frozen metrics, trajectories and CPU receipts")


if __name__ == "__main__":
    verify()

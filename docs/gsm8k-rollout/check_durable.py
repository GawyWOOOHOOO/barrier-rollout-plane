"""Independently verify payload, request and final-tensor receipts."""
import json
from pathlib import Path
import sqlite3
import sys


def check(root, manifest_path, receipts_path):
    m = json.loads(manifest_path.read_text())
    receipts = {Path(k).name:v for k,v in json.loads(receipts_path.read_text()).items()}
    cases = sorted(root.glob("*/result.json"))
    if len(cases) != len(receipts) or not cases:
        raise ValueError("wrong receipt coverage")
    for case in cases:
        r = json.loads(case.read_text())
        expected = []
        for w in r["history"]:
            for s in w["samples"]:
                position = 8*w["update"] + s["ordinal"]
                task = m["train"][position]
                req = {"task_id":task["task_id"],"prompt":task["prompt"],"ordinal":s["ordinal"],
                       "seed":100000*r["seed"]+position}
                pay = {k:s[k] for k in ("token_ids","text","stop_reason","behavior_logprobs","policy_id")}
                expected.append((s["sample_id"],r["run_id"],w["policy_id"],req,pay,"accepted",1))
        db = (case.parent/"rollouts.sqlite").resolve().as_uri() + "?mode=ro&immutable=1"
        with sqlite3.connect(db,uri=True) as connection:
            actual = [(sid,run,policy,json.loads(req),json.loads(pay),state,attempt)
                      for sid,run,policy,req,pay,state,attempt in connection.execute("""
                        SELECT sample_id,run_id,policy_id,request,payload,state,attempt
                        FROM samples ORDER BY seq
                      """)]
        if actual != expected:
            raise ValueError(f"durable request or payload diverged in {case.parent.name}")
        w = r["history"][-1]
        receipt = receipts[case.parent.name]
        if receipt != {"version":len(r["history"]),"adapter_sha256":r["final_adapter_sha256"],
                       "optimizer_sha256":w["optimizer_sha256"]}:
            raise ValueError(f"checkpoint receipt mismatch in {case.parent.name}")
    print(f"verified durable payloads and checkpoint receipts for {len(cases)} cases")


if __name__ == "__main__":
    check(*map(Path,sys.argv[1:]))

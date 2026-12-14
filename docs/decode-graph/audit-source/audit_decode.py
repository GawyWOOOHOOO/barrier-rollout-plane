"""CPU audit for the frozen decode probe. Refuses incomplete GPU comparisons."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sqlite3

from rollout_plane.ascending_tasks import evaluate


ARMS = ("dynamic", "static", "graph")


def read(path):
    return json.loads(path.read_text())


def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def compare(a, b):
    errors = []
    matches = 0
    exact = 0
    for x,y in zip(a,b,strict=True):
        if (x["token_ids"], x["stop_reason"], x["text"]) == (y["token_ids"], y["stop_reason"], y["text"]):
            matches += 1
            exact += x["behavior_logprobs"] == y["behavior_logprobs"]
            errors.extend(abs(p-q) for p,q in zip(x["behavior_logprobs"], y["behavior_logprobs"], strict=True))
    return {"sample_count":len(a),"token_stop_text_matches":matches,"exact_logprob_vectors":exact,
            "max_abs_logprob_on_matched":max(errors,default=None)}


def captures(case, arm, manifest):
    setup = case["setup"]
    if arm != "graph":
        return setup == []
    return (len(setup) == 1 and setup[0]["batch_width"] == 8
            and setup[0]["cache_capacity"] == manifest["cache_capacity"]
            and setup[0]["warmup_seconds"] > 0 and setup[0]["capture_seconds"] > 0)


def fingerprint(case):
    devices = case["runtime_fingerprint"]["cuda_devices"]
    require(len(devices) == 1 and "A6000" in next(iter(devices.values()))["name"], "wrong hardware")
    return case["runtime_fingerprint"]


def smoke(root, manifest):
    cases = {arm: read(root/f"smoke-{arm}"/"smoke.json") for arm in ARMS}
    rt = fingerprint(cases["dynamic"])
    for arm, case in cases.items():
        require(case["mode"] == arm and case["model_revision"] == manifest["model_revision"]
                and case["manifest_sha256"] == digest(manifest) and fingerprint(case) == rt
                and len(case["payloads"]) == 8 and captures(case,arm,manifest), "wrong smoke setup")
    a,b,c=(cases[arm]["payloads"] for arm in ARMS)
    dynamic = compare(a,c)
    static = compare(b,c)
    admit = (dynamic["token_stop_text_matches"] == static["token_stop_text_matches"] == 8
             and static["exact_logprob_vectors"] == 8
             and dynamic["max_abs_logprob_on_matched"] <= manifest["replay_atol"])
    return {"admit":admit,"manifest_sha256":digest(manifest),"runtime_fingerprint":rt,
            "graph_vs_dynamic":dynamic,"graph_vs_static":static,"setup":cases["graph"]["setup"]}


def check_samples(samples, tasks, manifest):
    for row, task in zip(samples,tasks,strict=True):
        scored = evaluate(task,row["text"])
        ids = row["token_ids"]
        require(row["task_id"] == task["task_id"] and all(row[k] == v for k,v in scored.items())
                and 0 < len(ids) <= manifest["cap"]
                and (row["stop_reason"] == "eos" or (row["stop_reason"] == "length" and len(ids) == manifest["cap"]))
                and len(row["behavior_logprobs"]) == len(ids)
                and all(math.isfinite(v) and v <= 0 for v in row["behavior_logprobs"]), "invalid score or payload")


def audit_case(path, manifest, arm, seed, rt):
    r = read(path/"result.json")
    require(r["arm"] == arm and r["seed"] == seed and r["width"] == 8 and fingerprint(r) == rt
            and r["manifest_sha256"] == digest(manifest) and r["model_revision"] == manifest["model_revision"]
            and captures(r,arm,manifest), "wrong case identity, runtime or capture count")
    run_id = digest({"manifest_sha256":digest(manifest),"seed":seed})
    require(r["run_id"] == run_id, "unexpected run identity")
    history = r["history"]
    require(history == [json.loads(line) for line in (path/"windows.jsonl").read_text().splitlines()]
            and len(history) == manifest["warmup"]+manifest["timed"], "incomplete update windows")
    adapter = r["initial_adapter_sha256"]
    ids = []
    effective = 0
    for i,w in enumerate(history):
        policy = f"{i}:{adapter}"
        require(w["update"] == i and w["policy_id"] == policy, "broken policy lineage")
        check_samples(w["samples"],manifest["train"][8*i:8*(i+1)],manifest)
        for j,row in enumerate(w["samples"]):
            sid = digest([run_id,policy,f"{i}:{j}"])
            require(row["sample_id"] == sid and row["policy_id"] == policy and row["ordinal"] == j
                    and row["version_lag"] == 0 and 0 <= row["replay_max_abs_error"] <= manifest["replay_atol"],
                    "invalid sample admission")
            ids.append(sid)
        require(w["accepted_tokens"] == sum(len(s["token_ids"]) for s in w["samples"])
                and 0 < w["generation_s"] <= w["window_s"], "invalid tokens or time")
        if i >= manifest["warmup"]:
            effective += w["grad_norm"] > 0 and adapter != w["next_adapter_sha256"]
        adapter = w["next_adapter_sha256"]
    require(len(ids) == len(set(ids)) and r["final_adapter_sha256"] == adapter, "duplicate or uncommitted samples")
    with sqlite3.connect((path/"rollouts.sqlite").resolve().as_uri()+"?mode=ro&immutable=1", uri=True) as db:
        require(db.execute("PRAGMA integrity_check").fetchone() == ("ok",), "SQLite integrity")
        for kind in ("completed","accepted"):
            rows = db.execute("SELECT sample_id FROM events WHERE kind=? ORDER BY seq",(kind,))
            require(ids == [sid for sid, in rows], "invalid SQLite completion/acceptance order")
    check_samples(r["evaluation"],manifest["eval"],manifest)
    timed = history[manifest["warmup"]:]
    require(sum(w["accepted_tokens"] for w in timed) == r["steady_tokens"]
            and sum(w["window_s"] for w in timed) <= r["steady_s"] <= r["full_s"], "invalid steady bounds")
    return r, {"steady_tps":r["steady_tokens"]/r["steady_s"],"steady_s":r["steady_s"],
               "generation_s":r["steady_generation_s"],"generation_tps":r["steady_tokens"]/r["steady_generation_s"],
               "warmup_s":r["warmup_s"],"load_s":r["load_s"],"setup":r["setup"],"full_s":r["full_s"],
               "eval_s":r["evaluation_s"],"effective_timed_updates":effective,
               "eos":sum(row["stop_reason"]=="eos" for w in timed for row in w["samples"])}


def compare_cases(left, right):
    comparison = compare([s for w in left["history"] for s in w["samples"]],
                         [s for w in right["history"] for s in w["samples"]])
    fields = ("policy_id","next_adapter_sha256","optimizer_sha256")
    state = sum(all(a[k] == b[k] for k in fields) for a,b in zip(left["history"],right["history"],strict=True))
    return {**comparison, "state_updates_matching":state, "exact_evaluation":left["evaluation"]==right["evaluation"]}


def study(root, manifest, gate):
    require(gate["admit"] and gate["manifest_sha256"] == digest(manifest), "not admitted")
    rows = []
    for seed in manifest["seeds"]:
        cases = {arm:audit_case(root/f"{seed}-{arm}",manifest,arm,seed,gate["runtime_fingerprint"]) for arm in ARMS}
        compare_dynamic = compare_cases(cases["dynamic"][0],cases["graph"][0])
        compare_static = compare_cases(cases["static"][0],cases["graph"][0])
        stats = {k:v[1] for k,v in cases.items()}
        g,d,s=(stats[k] for k in ("graph","dynamic","static"))
        ratio = g["steady_tps"]/d["steady_tps"]
        quality = (compare_dynamic["token_stop_text_matches"]==24 and compare_dynamic["state_updates_matching"]==3
                   and compare_dynamic["exact_evaluation"]
                   and compare_dynamic["max_abs_logprob_on_matched"]<=manifest["replay_atol"])
        rows.append({"seed":seed,"stats":stats,"graph_vs_dynamic":compare_dynamic,"graph_vs_static":compare_static,
                     "graph_dynamic_steady_ratio":ratio,"graph_static_steady_ratio":g["steady_tps"]/s["steady_tps"],
                     "graph_dynamic_full_inverse_wall_ratio":d["full_s"]/g["full_s"],
                     "passes":ratio>1.03 and quality and g["effective_timed_updates"]==2})
    return {"seeds":rows,"practical_win":all(row["passes"] for row in rows)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--manifest",type=Path,default=Path("configs/decode-graph.json"))
    p.add_argument("--gate",type=Path)
    a=p.parse_args()
    m=read(a.manifest)
    print(json.dumps(study(a.root,m,read(a.gate)) if a.gate else smoke(a.root,m),indent=2))


if __name__ == "__main__":
    main()

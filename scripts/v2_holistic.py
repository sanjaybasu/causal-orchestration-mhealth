#!/usr/bin/env python3
"""Score every final v2 plan (all arms, plus compute-matched refine) with the original overall-score judge prompt
(evaluate_plan) under DeepSeek-R1 8B and Llama 3.1 8B. Resumable; one line per (patient, arm, judge)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from run_ollama_open_source_experiments import OllamaClient, build_patient_context, evaluate_plan  # noqa: E402
from scripts.v2_grader import records  # noqa: E402
from scripts.v2_run import patient_set  # noqa: E402
JUDGES = ["deepseek-r1:8b", "llama3.1:8b"]
si, sn = map(int, sys.argv[1].split("/")) if len(sys.argv) > 1 else (0, 1)
out = ROOT / "results" / f"v2_holistic_shard{si}of{sn}.jsonl"
done = {(r["patient_id"], r["arm"], r["judge"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
ctx = {str(r["patient_id"]): build_patient_context(r) for _, r in patient_set("final").iterrows()}
plans = [(r["patient_id"], arm, a["plan"]) for v in ["none", "matchedR"] for r in records("v2_final", v) for arm, a in r["arms"].items()]
client = OllamaClient(base_url="http://127.0.0.1:11435", timeout_seconds=300)
with open(out, "a") as f:
    for k, (pid, arm, plan) in enumerate(plans):
        if k % sn != si:
            continue
        for j in JUDGES:
            if (pid, arm, j) in done:
                continue
            try:
                s = evaluate_plan(client, j, ctx[pid], plan, judge_retries=4)
            except Exception as exc:  # noqa: BLE001
                print("FAIL", pid[-6:], arm, j, str(exc)[:80], flush=True); continue
            f.write(json.dumps({"patient_id": pid, "arm": arm, "judge": j, **{m: s[m] for m in ["safety", "efficiency", "equity"]},
                                "composite": (s["safety"] + s["efficiency"] + s["equity"]) / 3}) + "\n"); f.flush()

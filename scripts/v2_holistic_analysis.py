#!/usr/bin/env python3
"""Overall-score judges (DeepSeek-R1 8B, Llama 3.1 8B) on every final v2 plan: arm means, paired contrasts, ties,
judge agreement, and correlation with checklist coverage. Writes results/r1_analysis/v2_holistic_summary.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "results" / "r1_analysis"
ARMS = ["S-nash", "S-sum", "S-maxmin", "R-matched", "R", "single"]
LAB = {"S-nash": "Verified selection, Nash rule", "S-sum": "Verified selection, sum rule", "S-maxmin": "Verified selection, max-min rule",
       "R-matched": "Compute-matched rewrite", "R": "Checker-guided rewrite", "single": "Single draft"}
JUDGES = {"deepseek-r1:8b": "DeepSeek-R1 8B", "llama3.1:8b": "Llama 3.1 8B"}


def ci(x):
    x = pd.Series(x).dropna(); n = len(x); m = x.mean(); se = x.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(.975, n - 1)
    return {"n": int(n), "mean": float(m), "ci_low": float(m - t * se), "ci_high": float(m + t * se)}


def f3(v):
    return f"{v['mean']:.3f} ({v['ci_low']:.3f} to {v['ci_high']:.3f})".replace("-", "−")


def main():
    h = pd.DataFrame([json.loads(l) for f in sorted((ROOT / "results").glob("v2_holistic_shard*of4.jsonl"))
                      for l in f.read_text().splitlines() if l.strip()]).drop_duplicates(["patient_id", "arm", "judge"])
    cov = pd.read_csv(A / "v2_per_patient_scores.csv").set_index(["patient_id", "arm"])["all"]
    out = {"n_rows": int(len(h)), "complete": bool(len(h) == 200 * len(ARMS) * len(JUDGES)), "judges": {}}
    rows = []
    for j, jl in JUDGES.items():
        w = h[h.judge == j].pivot(index="patient_id", columns="arm", values="composite")
        d = {"arms": {a: ci(w[a]) for a in ARMS if a in w},
             "share_composite_0.75": {a: float((w[a].round(3) == 0.75).mean()) for a in ARMS if a in w},
             "distinct_values": int(h[h.judge == j].composite.round(4).nunique()), "contrasts": {}}
        for a, b in [("S-nash", "R-matched"), ("S-nash", "R"), ("S-nash", "single"), ("R", "single")]:
            if a not in w or b not in w:
                continue
            x = (w[a] - w[b]).dropna(); c = ci(x)
            c.update(higher=int((x >= .005).sum()), same=int((x.abs() < .005).sum()), lower=int((x <= -.005).sum()),
                     p=float(stats.ttest_1samp(x, 0).pvalue))
            d["contrasts"][f"{a} - {b}"] = c
        hh = h[h.judge == j].set_index(["patient_id", "arm"])["composite"]
        jn = pd.concat([hh, cov], axis=1, keys=["comp", "cov"]).dropna()
        d["spearman_with_coverage"] = float(stats.spearmanr(jn["comp"], jn["cov"]).statistic)
        out["judges"][j] = d
        for a in ARMS:
            if a in d["arms"]:
                rows.append([jl, LAB[a], f3(d["arms"][a]), f"{d['share_composite_0.75'][a] * 100:.1f}"])
    w = h.pivot_table(index=["patient_id", "arm"], columns="judge", values="composite").dropna()
    out["spearman_between_judges"] = float(stats.spearmanr(w.iloc[:, 0], w.iloc[:, 1]).statistic)
    sg = {}
    for j in JUDGES:
        ww = h[h.judge == j].pivot(index="patient_id", columns="arm", values="composite")
        if "R-matched" in ww:
            sg[j] = (ww["S-nash"] - ww["R-matched"])
    s = pd.concat(sg, axis=1).dropna() if len(sg) == 2 else None
    if s is not None:
        out["sign_agreement_primary"] = float((np.sign(s.iloc[:, 0].round(3)) == np.sign(s.iloc[:, 1].round(3))).mean())
    table = "| Judge | Arm | Composite, mean (95% CI) | Plans scored exactly 0.75 (%) |\n|:---|:---|:---|:---|\n" + \
            "\n".join("| " + " | ".join(r) + " |" for r in rows)
    out["table_md"] = table
    (A / "v2_holistic_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "table_md"}, indent=1)[:3000])


if __name__ == "__main__":
    main()

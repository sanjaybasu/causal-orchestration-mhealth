#!/usr/bin/env python3
"""
Canonical v2 analysis for the PDIG revision. Reads panel verdicts and run records; writes
results/r1_analysis/v2_final_analysis.json (the single source for every v2 number in the manuscript).

  python scripts/v2_analysis.py
"""

import glob
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "r1_analysis" / "v2_final_analysis.json"
ARMS = ["S-nash", "S-sum", "S-maxmin", "R-matched", "R", "single", "v1-N", "v1-A", "v1-B"]
PRIMARY = ("S-nash", "R-matched")
CONTRASTS = [("S-nash", "R-matched"), ("S-nash", "R"), ("S-nash", "single"), ("S-nash", "v1-B"), ("S-nash", "v1-N"),
             ("S-nash", "S-sum"), ("S-nash", "S-maxmin"), ("R-matched", "R"), ("R", "single"), ("v1-N", "v1-B"),
             ("v1-A", "v1-N")]
TIE = 0.005
ACTION_LIMIT = 8


def load_panel(fname):
    rows = [json.loads(l) for l in (R / fname).read_text().splitlines()]
    return pd.DataFrame([{**{k: v for k, v in r.items() if k != "votes"},
                          "nogptoss": r["votes"]["qwen36_35b"] and r["votes"]["medgemma27b"]} for r in rows])


def records(pattern):
    return [json.loads(l) for f in sorted(glob.glob(str(R / pattern))) for l in open(f) if l.strip()]


def per_patient(d, col):
    g = d.groupby(["patient_id", "arm"])
    out = pd.DataFrame({"all": g[col].mean(),
                        "visible": d[~d.eval_only].groupby(["patient_id", "arm"])[col].mean(),
                        "heldout": d[d.eval_only].groupby(["patient_id", "arm"])[col].mean()})
    for dom in ["safety", "efficiency", "equity"]:
        out[dom] = d[d.domain == dom].groupby(["patient_id", "arm"])[col].mean()
        out[f"heldout_{dom}"] = d[d.eval_only & (d.domain == dom)].groupby(["patient_id", "arm"])[col].mean()
    out["medrec"] = d[d["item"] == "U-3"].groupby(["patient_id", "arm"])[col].mean()  # universal held-out item
    out["heldout_other"] = d[d.eval_only & (d["item"] != "U-3")].groupby(["patient_id", "arm"])[col].mean()
    eq = d[d.domain == "equity"]
    out["equity_u4"] = eq[eq["item"] == "U-4"].groupby(["patient_id", "arm"])[col].mean()
    out["equity_ma3"] = eq[eq["item"] == "MA-3"].groupby(["patient_id", "arm"])[col].mean()
    out["equity_non_u4"] = eq[eq["item"] != "U-4"].groupby(["patient_id", "arm"])[col].mean()
    need_spec = eq[~eq["item"].isin(["U-4", "MA-3"])]
    out["equity_need_specific"] = need_spec.groupby(["patient_id", "arm"])[col].mean()
    out["equity_need_specific_visible"] = need_spec[~need_spec.eval_only].groupby(["patient_id", "arm"])[col].mean()
    out["equity_need_specific_heldout"] = need_spec[need_spec.eval_only].groupby(["patient_id", "arm"])[col].mean()
    out["mindomain"] = d.groupby(["patient_id", "arm", "domain"])[col].mean().unstack().min(1)
    return out


def mean_ci(x):
    x = pd.Series(x).dropna()
    n = len(x)
    se = x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    tc = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
    return {"n": int(n), "mean": float(x.mean()), "ci_low": float(x.mean() - tc * se), "ci_high": float(x.mean() + tc * se)}


def paired(w, m, a, b):
    d = (w[m][a] - w[m][b]).dropna()
    res = mean_ci(d)
    res["p"] = float(stats.ttest_1samp(d, 0).pvalue) if len(d) > 1 else np.nan
    nz = d[d.abs() > 1e-12]
    res["wilcoxon_p"] = float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else np.nan
    res.update(higher=int((d >= TIE).sum()), same=int((d.abs() < TIE).sum()), lower=int((d <= -TIE).sum()),
               p05=float(d.quantile(.05)), p25=float(d.quantile(.25)), median=float(d.median()),
               p75=float(d.quantile(.75)), p95=float(d.quantile(.95)))
    return res


def main():
    panel = pd.concat([load_panel("v2_final_panel.jsonl"), load_panel("v2_final_matchedR_panel.jsonl"),
                       load_panel("v1final_panel.jsonl")], ignore_index=True)
    race_panel = load_panel("v2_final_race_panel.jsonl")
    v2 = {r["patient_id"]: r for r in records("v2_final_none_shard*of3.jsonl")}
    mr = {r["patient_id"]: r for r in records("v2_final_matchedR_shard*of3.jsonl")}
    v1 = {r["patient_id"]: r for r in records("v1final_none_shard*.jsonl")}
    words = {}
    for src in (v2, mr, v1):
        for p, r in src.items():
            for arm, a in r["arms"].items():
                words[(p, arm)] = a.get("words", len(str(a["plan"]).split()))
    res = {"n_patients": len(v2), "n_decisions": int(len(panel)), "tie_threshold": TIE}

    for col, label in [("majority", "panel"), ("nogptoss", "qwen_medgemma_only")]:
        pp = per_patient(panel, col)
        pp["words"] = [words.get(i, np.nan) for i in pp.index]
        w = pp.unstack("arm")
        block = {"arms": {}, "contrasts": {}}
        for arm in ARMS:
            if arm in w["all"]:
                block["arms"][arm] = {m: mean_ci(w[m][arm]) for m in
                                      ["all", "visible", "heldout", "safety", "efficiency", "equity", "mindomain", "words",
                                       "heldout_safety", "heldout_efficiency", "heldout_equity", "medrec", "heldout_other",
                                       "equity_u4", "equity_ma3", "equity_non_u4", "equity_need_specific",
                                       "equity_need_specific_visible", "equity_need_specific_heldout"]}
        for a, b in CONTRASTS:
            block["contrasts"][f"{a} - {b}"] = {m: paired(w, m, a, b) for m in
                                                ["all", "equity", "safety", "efficiency", "mindomain", "heldout", "medrec",
                                                 "heldout_other", "equity_u4", "equity_ma3", "equity_non_u4",
                                                 "equity_need_specific", "equity_need_specific_visible",
                                                 "equity_need_specific_heldout", "words"]}
        res[label] = block
        if label == "panel":
            diff = (w["all"][PRIMARY[0]] - w["all"][PRIMARY[1]]).rename("d_all").to_frame()
            diff["d_equity"] = w["equity"][PRIMARY[0]] - w["equity"][PRIMARY[1]]
            diff.reset_index().to_csv(R / "r1_analysis" / "v2_primary_paired_differences.csv", index=False)
            pp.reset_index().to_csv(R / "r1_analysis" / "v2_per_patient_scores.csv", index=False)
            pp_panel = pp

    # Complete-plan rate: every visible (shown-to-planner) item met, panel majority
    cv = panel[~panel.eval_only].groupby(["patient_id", "arm"]).majority.min().unstack()
    res["complete_visible"] = {a: {"n": int(cv[a].sum()), "of": int(cv[a].notna().sum())} for a in ARMS if a in cv}
    a_, b_ = PRIMARY
    res["complete_visible"]["discordant_primary"] = {"nash_only": int(((cv[a_] == 1) & (cv[b_] == 0)).sum()),
                                                     "rmatched_only": int(((cv[a_] == 0) & (cv[b_] == 1)).sum())}

    # Subgroups for the primary contrast (R1 comment 5)
    c = pd.read_parquet(ROOT / "data" / "real_cohort_analytic.parquet").set_index("patient_id")
    diff = pd.read_csv(R / "r1_analysis" / "v2_primary_paired_differences.csv").set_index("patient_id")
    sub = c.loc[diff.index]
    race = sub["race_ethnicity"].astype(str)
    diff["race3"] = np.where(race.str.contains("Black"), "Black", np.where(race == "White", "White", "Other"))
    diff["state"] = sub["state"].astype(str)
    diff["any_social_need"] = np.where(sub["sdoh_count"] >= 1, "Yes", "No")
    diff["social_count3"] = pd.cut(sub["sdoh_count"], [-1, 0, 1, 99], labels=["0", "1", ">=2"]).astype(str)
    sg = {}
    for var in ["race3", "state", "any_social_need", "social_count3"]:
        sg[var] = {"levels": {lvl: {"all": mean_ci(g["d_all"]), "equity": mean_ci(g["d_equity"])}
                              for lvl, g in diff.groupby(var)}}
        for m in ["d_all", "d_equity"]:
            dd = diff.dropna(subset=[m])
            fit = smf.ols(f"{m} ~ C({var})", data=dd).fit()
            sg[var][f"interaction_p_{m[2:]}"] = float(fit.f_pvalue)
    res["subgroups_primary"] = sg

    # Race-swap stability (165 patients with a Black/White counterfactual)
    o = per_patient(panel[panel.arm.isin(["S-nash", "S-sum", "S-maxmin", "R", "single"])], "majority")
    s = per_patient(race_panel, "majority")
    j = o[["all"]].join(s[["all"]], rsuffix="_swap", how="inner")
    m = panel.merge(race_panel, on=["patient_id", "arm", "item"], suffixes=("", "_swap"))
    rs = {"n_patients": int(j.index.get_level_values(0).nunique()), "arms": {}}
    for arm in ["S-nash", "S-sum", "S-maxmin", "R", "single"]:
        jj = j.xs(arm, level="arm")
        mm = m[m.arm == arm]
        rs["arms"][arm] = {"signed_change": mean_ci(jj["all_swap"] - jj["all"]),
                           "abs_change": mean_ci((jj["all_swap"] - jj["all"]).abs()),
                           "verdict_flip_rate": float((mm.majority != mm.majority_swap).mean())}
    absd = (j["all_swap"] - j["all"]).abs().unstack("arm")
    rs["S-nash_minus_R_abs_change"] = mean_ci(absd["S-nash"] - absd["R"])
    rs["S-nash_minus_single_abs_change"] = mean_ci(absd["S-nash"] - absd["single"])
    res["race_swap"] = rs

    # Compute (calls and approximate tokens per patient)
    comp = {}
    for ph in ["selection_shared", "R", "single"]:
        calls = [r["compute"].get(ph, {}).get("calls", 0) for r in v2.values()]
        toks = [r["compute"].get(ph, {}).get("approx_tokens", 0) for r in v2.values()]
        comp[ph] = {"calls_median": float(np.median(calls)), "calls_iqr": [float(np.percentile(calls, 25)), float(np.percentile(calls, 75))],
                    "tokens_median": float(np.median(toks))}
    mc = [r["arms"]["R-matched"]["calls"] for r in mr.values()]
    mb = [r["arms"]["R-matched"]["call_budget"] for r in mr.values()]
    comp["R-matched"] = {"calls_median": float(np.median(mc)), "budget_median": float(np.median(mb)),
                         "used_over_budget_mean": float(np.mean(np.array(mc) / np.array(mb))),
                         "rounds_median": float(np.median([r["arms"]["R-matched"]["rounds"] for r in mr.values()]))}
    comp["selection_sets_differ"] = {"nash_vs_sum": int(sum(r["arms"]["S-nash"]["chosen"] != r["arms"]["S-sum"]["chosen"] for r in v2.values())),
                                     "nash_vs_maxmin": int(sum(r["arms"]["S-nash"]["chosen"] != r["arms"]["S-maxmin"]["chosen"] for r in v2.values())),
                                     "n": len(v2)}
    comp["gap_filled_median"] = float(np.median([r.get("n_gap_filled", 0) for r in v2.values()]))
    comp["items_per_patient_median"] = float(np.median([len(r["items"]) for r in v2.values()]))
    comp["visible_items_per_patient_median"] = float(np.median([len(r["visible"]) for r in v2.values()]))
    comp["budget_binding_patients"] = int(sum(len(r["visible"]) > 8 for r in v2.values()))
    q = lambda x: [float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75)), int(min(x)), int(max(x))]  # noqa: E731
    comp["items_median_iqr_range"] = q([len(r["items"]) for r in v2.values()])
    comp["visible_median_iqr_range"] = q([len(r["visible"]) for r in v2.values()])
    comp["pool_median_iqr_range"] = q([len(r["pool"]) for r in v2.values()])
    comp["patients_with_gap_fill"] = int(sum(r.get("n_gap_filled", 0) > 0 for r in v2.values()))
    comp["patients_with_excluded_action"] = int(sum(len(r["excluded"]) > 0 for r in v2.values()))
    comp["pool_covers_all_visible"] = int(sum(all(r["cover"].get(i) for i in r["visible"]) for r in v2.values()))
    comp["nash_checker_full_coverage"] = int(sum(all(v == 1 for v in r["arms"]["S-nash"]["selection_coverage"].values()) for r in v2.values()))
    pw = pp_panel.unstack("arm")["all"]
    bind = [p for p, r in v2.items() if len(r["visible"]) > ACTION_LIMIT]
    x = pw.loc[bind]
    comp["binding_rules_equal_coverage"] = int((((x["S-nash"] - x["S-sum"]).abs() < TIE) & ((x["S-nash"] - x["S-maxmin"]).abs() < TIE)).sum())
    res["compute_and_selection"] = comp

    # Cohort and sample-split verification (disjoint development vs evaluation samples)
    holdout_ids = set((ROOT / "data" / "prompt_dev_exclusion.txt").read_text().split())
    eval_ids = set((ROOT / "data" / "r1_patient_ids.txt").read_text().split())
    dev_ids = set((ROOT / "data" / "v2_dev_ids.txt").read_text().split())
    analytic_ids = set(c.index.astype(str))
    assert holdout_ids.issubset(dev_ids) and len(dev_ids & eval_ids) == 0 and len(holdout_ids & eval_ids) == 0
    res["cohort_split"] = {
        "analytic_n": len(analytic_ids),
        "holdout_n": len(holdout_ids),
        "eligible_n": len(analytic_ids - holdout_ids),
        "eval_n": len(eval_ids),
        "remaining_unselected_n": len(analytic_ids - holdout_ids - eval_ids),
        "extra_dev_n": len(dev_ids - holdout_ids),
        "dev_total_n": len(dev_ids),
        "unused_n": len(analytic_ids - dev_ids - eval_ids),
        "overlap_dev_eval": len(dev_ids & eval_ids),
    }

    agr = R / "r1_analysis" / "v2_final_panel_agreement.json"
    if agr.exists():
        res["panel_agreement"] = {k: v for k, v in json.loads(agr.read_text()).items() if k != "per_item"}

    # All-9-arms panel agreement (same bootstrap seed=1, B=1000 as scripts/v2_grader.py)
    all_rows = [json.loads(l) for f in ("v2_final_panel.jsonl", "v2_final_matchedR_panel.jsonl", "v1final_panel.jsonl")
                for l in (R / f).read_text().splitlines() if l.strip()]
    gnames = ["gptoss20b", "qwen36_35b", "medgemma27b"]
    def _cohen(a, b):
        a, b = np.asarray(a, bool), np.asarray(b, bool)
        po = (a == b).mean()
        pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
        return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")
    def _fleiss(M):
        M = np.asarray(M, float)
        _, k = M.shape
        p1 = M.mean()
        P = ((M.sum(1) ** 2 + (k - M.sum(1)) ** 2) - k) / (k * (k - 1))
        pe = p1 ** 2 + (1 - p1) ** 2
        return float((P.mean() - pe) / (1 - pe)) if pe < 1 else float("nan")
    def _agr_stats(srows):
        V = {k: [r["votes"][k] for r in srows] for k in gnames}
        out = {f"{a} vs {b}": _cohen(V[a], V[b]) for i, a in enumerate(gnames) for b in gnames[i + 1:]}
        out["fleiss"] = _fleiss(np.array([[r["votes"][k] for k in gnames] for r in srows]))
        return out
    pts_all = sorted({r["patient_id"] for r in all_rows})
    by_pt_all = {p: [r for r in all_rows if r["patient_id"] == p] for p in pts_all}
    rng_all = random.Random(1)
    pt_est = _agr_stats(all_rows)
    boots_all = [_agr_stats([r for p in rng_all.choices(pts_all, k=len(pts_all)) for r in by_pt_all[p]]) for _ in range(1000)]
    res["panel_agreement_all9"] = {
        **{k: {"kappa": v, "ci_low": float(np.percentile([b[k] for b in boots_all], 2.5)),
               "ci_high": float(np.percentile([b[k] for b in boots_all], 97.5))} for k, v in pt_est.items()},
        "n_decisions": len(all_rows),
        "n_patients": len(pts_all),
    }

    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()

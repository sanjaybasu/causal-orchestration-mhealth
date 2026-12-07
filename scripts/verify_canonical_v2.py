#!/usr/bin/env python3
"""
Re-derive every v2 number in CANONICAL_NUMBERS_v2.md two ways and compare:
  (a) from the public S1 Data files alone (s1_data/), and
  (b) from the internal analysis output (results/r1_analysis/*.json, written by scripts/v2_analysis.py,
      v2_holistic_analysis.py, and v2_physician_analysis.py; results/ is not in the repository).
Without results/, only the comparison with S1 Data runs. Exit 1 on any mismatch.

  python scripts/verify_canonical_v2.py            # compare
  python scripts/verify_canonical_v2.py --write    # (re)write the v2 tables in docs/CANONICAL_NUMBERS_v2.md
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PKG = Path(__file__).resolve().parents[1]
S1 = PKG / "s1_data"
CANON = PKG / "docs" / "CANONICAL_NUMBERS_v2.md"
ARMS = ["S-nash", "S-sum", "S-maxmin", "R-matched", "R", "single", "v1-N", "v1-A", "v1-B"]
CONTRASTS = [("S-nash", "R-matched"), ("S-nash", "R"), ("S-nash", "single"), ("S-nash", "v1-B"), ("S-nash", "v1-N"),
             ("S-nash", "S-sum"), ("S-nash", "S-maxmin"), ("R-matched", "R"), ("R", "single"), ("v1-N", "v1-B"), ("v1-A", "v1-N")]
METRICS = ["all", "visible", "heldout", "safety", "efficiency", "equity", "mindomain", "medrec", "heldout_other"]
ARM_ONLY = ["heldout_safety", "heldout_equity"]
EQUITY_SUBS = ["equity_u4", "equity_ma3", "equity_non_u4", "equity_need_specific",
               "equity_need_specific_visible", "equity_need_specific_heldout"]


def ci(x):
    x = pd.Series(x).dropna()
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    t = stats.t.ppf(0.975, len(x) - 1)
    return f"{m * 100:.1f} ({(m - t * se) * 100:.1f} to {(m + t * se) * 100:.1f})"


def fmt(v):
    return f"{v['mean'] * 100:.1f} ({v['ci_low'] * 100:.1f} to {v['ci_high'] * 100:.1f})"


def per_patient(v, col="panel_majority"):
    g = lambda d: d.groupby(["study_id", "arm"])[col].mean()  # noqa: E731
    eq = v[v.domain == "equity"]
    ns = eq[~eq["item"].isin(["U-4", "MA-3"])]
    out = pd.DataFrame({
        "all": g(v), "visible": g(v[v.held_out == 0]), "heldout": g(v[v.held_out == 1]),
        "medrec": g(v[v["item"] == "U-3"]), "heldout_other": g(v[(v.held_out == 1) & (v["item"] != "U-3")]),
        "equity_u4": g(eq[eq["item"] == "U-4"]),
        "equity_ma3": g(eq[eq["item"] == "MA-3"]),
        "equity_non_u4": g(eq[eq["item"] != "U-4"]),
        "equity_need_specific": g(ns),
        "equity_need_specific_visible": g(ns[ns.held_out == 0]),
        "equity_need_specific_heldout": g(ns[ns.held_out == 1]),
    })
    for k in ["safety", "efficiency", "equity"]:
        out[k] = g(v[v.domain == k])
        out[f"heldout_{k}"] = g(v[(v.held_out == 1) & (v.domain == k)])
    out["mindomain"] = v.groupby(["study_id", "arm", "domain"])[col].mean().unstack().min(1)
    return out


PHYS = ["basu", "morgan", "moher"]
PHYS_S1 = {"basu": "physician_1_author", "morgan": "physician_2", "moher": "physician_3"}


def wilson(k, n):
    from statsmodels.stats.proportion import proportion_confint
    lo, hi = proportion_confint(k, n, method="wilson")
    return f"{k} of {n} ({k / n * 100:.1f}; {lo * 100:.1f} to {hi * 100:.1f})"


def phys_points(pc, pp):
    out = {f"phys.agree_pct.{r}_vs_panel": f"{pc[f'{r} vs panel']['agree_pct']:.1f}" for r in PHYS}
    for a in ["S-nash", "R-matched", "v1-B", "single"]:
        out[f"phys.yes_pct.{a}"] = f"{pc['physician_yes_pct_by_arm'][a]:.1f}"
        out[f"phys.panel_yes_pct_sample.{a}"] = f"{pc['panel_yes_pct_by_arm'][a]:.1f}"
        for r in PHYS:
            out[f"phys.yes_pct.{r}.{a}"] = f"{pc['physician_yes_pct_by_arm_by_rater'][r][a]:.1f}"
    for r in PHYS + ["majority", "majority_without_author"]:
        x = pp[f"prefer_selection_{r}"]
        out[f"phys.prefer_selection.{r}"] = wilson(x["k"], x["n"])
    for a in ["S-nash", "R-matched"]:
        for r in PHYS + ["any_physician"]:
            x = pp[f"flagged_by_{r}_{a}"]
            out[f"phys.flagged.{r}.{a}"] = f"{x['k']} of {x['n']}"
    return out


def phys_points_s1(pc, pp):
    """Same keys as phys_points, from the public S1 physician files only."""
    out = {f"phys.agree_pct.{r}_vs_panel": f"{(pc[r] == pc.panel_majority).mean() * 100:.1f}" for r in PHYS}
    for a in ["S-nash", "R-matched", "v1-B", "single"]:
        g = pc[pc.arm == a]
        out[f"phys.yes_pct.{a}"] = f"{g[PHYS].values.mean() * 100:.1f}"
        out[f"phys.panel_yes_pct_sample.{a}"] = f"{g.panel_majority.mean() * 100:.1f}"
        for r in PHYS:
            out[f"phys.yes_pct.{r}.{a}"] = f"{g[r].mean() * 100:.1f}"
    sel = pd.DataFrame({r: pp[f"{PHYS_S1[r]}_preferred_arm"] == "S-nash" for r in PHYS})
    for r in PHYS:
        out[f"phys.prefer_selection.{r}"] = wilson(int(sel[r].sum()), len(sel))
    out["phys.prefer_selection.majority"] = wilson(int((sel.sum(1) >= 2).sum()), len(sel))
    na = sel[["morgan", "moher"]]
    agree = na[na.nunique(1) == 1]
    out["phys.prefer_selection.majority_without_author"] = wilson(int(agree.all(1).sum()), len(agree))
    for a in ["S-nash", "R-matched"]:
        f = pd.DataFrame({r: pp[f"{PHYS_S1[r]}_flag_{a}"] for r in PHYS})
        for r in PHYS:
            out[f"phys.flagged.{r}.{a}"] = f"{int(f[r].sum())} of {len(f)}"
        out[f"phys.flagged.any_physician.{a}"] = f"{int(f.any(axis=1).sum())} of {len(f)}"
    return out


def from_s1():
    v = pd.read_csv(S1 / "S1_votes.csv")
    o = v[v.condition == "original"].copy()
    vals = {"n_patients": str(o.study_id.nunique()),
            "n_panel_decisions_v2_arms": str(int((~o.arm.str.startswith("v1") & (o.arm != "R-matched")).sum())),
            "n_panel_decisions_all9": str(int(len(o)))}
    for label, col in [("panel", "panel_majority"), ("qm", "qm")]:
        o["qm"] = (o.vote_qwen36_35b & o.vote_medgemma27b).astype(int)
        w = per_patient(o, col).unstack("arm")
        for a in ARMS:
            for m in METRICS + ARM_ONLY:
                vals[f"{label}.{a}.{m}"] = ci(w[m][a])
        for a, b in CONTRASTS:
            for m in METRICS:
                vals[f"{label}.{a} - {b}.{m}"] = ci(w[m][a] - w[m][b])
            d = w["all"][a] - w["all"][b]
            vals[f"{label}.{a} - {b}.higher/same/lower"] = f"{(d >= .005).sum()}/{(d.abs() < .005).sum()}/{(d <= -.005).sum()}"
        for m in EQUITY_SUBS:
            vals[f"{label}.S-nash.{m}"] = ci(w[m]["S-nash"])
            vals[f"{label}.R-matched.{m}"] = ci(w[m]["R-matched"])
            vals[f"{label}.S-nash - R-matched.{m}"] = ci(w[m]["S-nash"] - w[m]["R-matched"])
            if label == "panel":
                vals[f"equity_sub.{m}.n"] = str(int((w[m]["S-nash"] - w[m]["R-matched"]).dropna().shape[0]))
    cv = o[o.held_out == 0].groupby(["study_id", "arm"]).panel_majority.min().unstack()
    for a in ARMS:
        vals[f"complete_visible.{a}"] = f"{int(cv[a].sum())} of {int(cv[a].notna().sum())} ({cv[a].mean() * 100:.1f}%)"
    vals["complete_visible.discordant S-nash only/R-matched only"] = (
        f"{int(((cv['S-nash'] == 1) & (cv['R-matched'] == 0)).sum())}/{int(((cv['S-nash'] == 0) & (cv['R-matched'] == 1)).sum())}")
    s = v[v.condition == "race_swap"]
    po, ps = per_patient(o)["all"], per_patient(s)["all"]
    j = pd.concat([po, ps], axis=1, keys=["o", "s"]).dropna()
    m = o.merge(s, on=["study_id", "arm", "item"], suffixes=("", "_s"))
    vals["race.n_patients"] = str(j.index.get_level_values(0).nunique())
    for a in ["S-nash", "S-sum", "S-maxmin", "R", "single"]:
        jj = j.xs(a, level="arm")
        vals[f"race.{a}.abs_change"] = ci((jj.s - jj.o).abs())
        vals[f"race.{a}.signed_change"] = ci(jj.s - jj.o)
        vals[f"race.{a}.flip_pct"] = f"{(m[m.arm == a].panel_majority != m[m.arm == a].panel_majority_s).mean() * 100:.1f}"
    absd = (j.s - j.o).abs().unstack("arm")
    vals["race.S-nash - R.abs_change"] = ci(absd["S-nash"] - absd["R"])
    vals["race.S-nash - single.abs_change"] = ci(absd["S-nash"] - absd["single"])
    pc = pd.read_csv(S1 / "S1_physician_checklist.csv").rename(columns={"physician_1_author": "basu", "physician_2": "morgan", "physician_3": "moher"})
    pp = pd.read_csv(S1 / "S1_physician_pairs.csv")
    vals.update(phys_points_s1(pc, pp))
    return vals


def from_json():
    r = json.loads((PKG / "results" / "r1_analysis" / "v2_final_analysis.json").read_text())
    vals = {"n_patients": str(r["n_patients"]), "n_panel_decisions_v2_arms": str(r["panel_agreement"]["n_decisions"])}
    for label, key in [("panel", "panel"), ("qm", "qwen_medgemma_only")]:
        for a in ARMS:
            for m in METRICS + ARM_ONLY:
                vals[f"{label}.{a}.{m}"] = fmt(r[key]["arms"][a][m])
        for a, b in CONTRASTS:
            c = r[key]["contrasts"][f"{a} - {b}"]
            for m in METRICS:
                if m in c:
                    vals[f"{label}.{a} - {b}.{m}"] = fmt(c[m])
            vals[f"{label}.{a} - {b}.higher/same/lower"] = f"{c['all']['higher']}/{c['all']['same']}/{c['all']['lower']}"
        for m in EQUITY_SUBS:
            vals[f"{label}.S-nash.{m}"] = fmt(r[key]["arms"]["S-nash"][m])
            vals[f"{label}.R-matched.{m}"] = fmt(r[key]["arms"]["R-matched"][m])
            vals[f"{label}.S-nash - R-matched.{m}"] = fmt(r[key]["contrasts"]["S-nash - R-matched"][m])
            if label == "panel":
                vals[f"equity_sub.{m}.n"] = str(r[key]["contrasts"]["S-nash - R-matched"][m]["n"])
    if "cohort_split" in r:
        for k, v in r["cohort_split"].items():
            vals[f"cohort_split.{k}"] = str(v)
    rs = r["race_swap"]
    vals["race.n_patients"] = str(rs["n_patients"])
    for a, v in rs["arms"].items():
        vals[f"race.{a}.abs_change"] = fmt(v["abs_change"])
        vals[f"race.{a}.signed_change"] = fmt(v["signed_change"])
        vals[f"race.{a}.flip_pct"] = f"{v['verdict_flip_rate'] * 100:.1f}"
    vals["race.S-nash - R.abs_change"] = fmt(rs["S-nash_minus_R_abs_change"])
    vals["race.S-nash - single.abs_change"] = fmt(rs["S-nash_minus_single_abs_change"])
    pa = r["panel_agreement"]
    for k, v in pa.items():
        if isinstance(v, dict):
            vals[f"kappa.{k}"] = f"{v['kappa']:.2f} ({v['ci_low']:.2f} to {v['ci_high']:.2f})"
    if "panel_agreement_all9" in r:
        pa9 = r["panel_agreement_all9"]
        vals["n_panel_decisions_all9"] = str(pa9["n_decisions"])
        for k, v in pa9.items():
            if isinstance(v, dict):
                vals[f"kappa.all9.{k}"] = f"{v['kappa']:.2f} ({v['ci_low']:.2f} to {v['ci_high']:.2f})"
    comp = r["compute_and_selection"]
    vals["compute.selection_calls_median"] = f"{comp['selection_shared']['calls_median']:.0f}"
    vals["compute.selection_tokens_median"] = f"{comp['selection_shared']['tokens_median']:.0f}"
    vals["compute.R_calls_median"] = f"{comp['R']['calls_median']:.0f}"
    vals["compute.R_tokens_median"] = f"{comp['R']['tokens_median']:.0f}"
    for ph in ["selection_shared", "R"]:
        lo, hi = comp[ph]["calls_iqr"]
        vals[f"compute.{ph}_calls_median_iqr"] = f"{comp[ph]['calls_median']:.0f} ({lo:.0f} to {hi:.0f})"
    pc = r["panel"]["contrasts"]["S-nash - R-matched"]["all"]
    vals["panel.S-nash - R-matched.all.median_p05_p95"] = f"{pc['median'] * 100:.1f}; {pc['p05'] * 100:.1f}; {pc['p95'] * 100:.1f}"
    vals["compute.R-matched_calls_median"] = f"{comp['R-matched']['calls_median']:.0f}"
    vals["compute.R-matched_rounds_median"] = f"{comp['R-matched']['rounds_median']:.0f}"
    vals["selection.nash_vs_sum_sets_differ"] = f"{comp['selection_sets_differ']['nash_vs_sum']} of {comp['selection_sets_differ']['n']}"
    vals["selection.nash_vs_maxmin_sets_differ"] = f"{comp['selection_sets_differ']['nash_vs_maxmin']} of {comp['selection_sets_differ']['n']}"
    vals["selection.budget_binding_patients"] = str(comp["budget_binding_patients"])
    vals["selection.binding_rules_equal_coverage"] = f"{comp['binding_rules_equal_coverage']} of {comp['budget_binding_patients']}"
    vals["checklist.items_per_patient_median"] = f"{comp['items_per_patient_median']:.0f}"
    vals["checklist.visible_items_per_patient_median"] = f"{comp['visible_items_per_patient_median']:.0f}"
    for k in ["items_median_iqr_range", "visible_median_iqr_range", "pool_median_iqr_range"]:
        m, a, b, lo, hi = comp[k]
        vals[f"checklist.{k}"] = f"{m:.0f} (IQR {a:.0f} to {b:.0f}; range {lo} to {hi})"
    for k in ["patients_with_gap_fill", "patients_with_excluded_action", "pool_covers_all_visible", "nash_checker_full_coverage"]:
        vals[f"selection.{k}"] = f"{comp[k]} of 200"
    for var, s in r["subgroups_primary"].items():
        for lvl, x in s["levels"].items():
            vals[f"subgroup.{var}.{lvl}.all"] = f"n={x['all']['n']}; " + fmt(x["all"])
            vals[f"subgroup.{var}.{lvl}.equity"] = fmt(x["equity"])
        vals[f"subgroup.{var}.interaction_p_all"] = f"{s['interaction_p_all']:.3f}"
        vals[f"subgroup.{var}.interaction_p_equity"] = f"{s['interaction_p_equity']:.2g}"
    for a, v in r["complete_visible"].items():
        if a != "discordant_primary":
            vals[f"complete_visible.{a}"] = f"{v['n']} of {v['of']} ({v['n'] / v['of'] * 100:.1f}%)"
    dp = r["complete_visible"]["discordant_primary"]
    vals["complete_visible.discordant S-nash only/R-matched only"] = f"{dp['nash_only']}/{dp['rmatched_only']}"
    # Overall-score judges on the prompt-level (v1) arms
    a1 = PKG / "results" / "r1_analysis"
    pa1 = json.loads((a1 / "r1_three_arm_n200_paired_analyses.json").read_text())
    ja1 = json.loads((a1 / "r1_three_arm_n200_judge_agreement.json").read_text())
    f3 = lambda x: f"{x['mean_diff']:.3f} ({x['ci_low']:.3f} to {x['ci_high']:.3f})"  # noqa: E731
    for c in ["N-B", "N-A"]:
        vals[f"v1judge.deepseek.{c}.composite"] = f3(pa1[c]["composite"])
    x = pa1["N-B"]["composite"]
    vals["v1judge.deepseek.N-B.improved/tied/worse"] = f"{x['improved']}/{x['tied']}/{x['worse']}"
    for j, v in ja1["effect_by_judge"].items():
        for m in ["safety", "efficiency", "equity", "composite"]:
            vals[f"v1judge.{j}.N-B.{m}"] = f3(v[m])
    for m, v in ja1["icc2_1"].items():
        vals[f"v1judge.icc2_1_all_three.{m}"] = f"{v['all_three']:.2f}"
    for k, v in ja1["sign_agreement_NB_composite"].items():
        vals[f"v1judge.sign_agreement.{k}"] = f"{v * 100:.1f}"
    hs = json.loads((PKG / "results" / "r1_analysis" / "v2_holistic_summary.json").read_text())
    assert hs["complete"]
    for j, d in hs["judges"].items():
        for a, v in d["arms"].items():
            vals[f"overall.{j}.{a}"] = f3({"mean_diff": v["mean"], "ci_low": v["ci_low"], "ci_high": v["ci_high"]})
            vals[f"overall.{j}.{a}.pct_0.75"] = f"{d['share_composite_0.75'][a] * 100:.1f}"
        for c, v in d["contrasts"].items():
            vals[f"overall.{j}.{c}"] = f3({"mean_diff": v["mean"], "ci_low": v["ci_low"], "ci_high": v["ci_high"]})
            vals[f"overall.{j}.{c}.higher/same/lower"] = f"{v['higher']}/{v['same']}/{v['lower']}"
        vals[f"overall.{j}.spearman_with_coverage"] = f"{d['spearman_with_coverage']:.2f}"
    vals["overall.spearman_between_judges"] = f"{hs['spearman_between_judges']:.2f}"
    vals["overall.sign_agreement_primary_pct"] = f"{hs['sign_agreement_primary'] * 100:.1f}"
    ph = json.loads((PKG / "results" / "r1_analysis" / "v2_physician_summary.json").read_text())
    assert ph["n_checklist"] == 150 and not any(ph["missing_checklist"].values())
    k2 = lambda x: f"{x['kappa']:.2f} ({x['ci'][0]:.2f} to {x['ci'][1]:.2f})"  # noqa: E731
    pc, pp = ph["checklist"], ph["pairs"]
    for rater in PHYS:
        vals[f"phys.kappa.{rater}_vs_panel"] = k2(pc[f"{rater} vs panel"])
    vals["phys.fleiss.all_three"] = k2(pc["fleiss physicians all"])
    vals["phys.kappa.nonauthor_pair"] = k2(pc["cohen physicians without_author"])
    vals["phys.kappa.majority_vs_panel"] = k2(pc["physician majority all vs panel"])
    vals["phys.kappa.nonauthor_pooled_vs_panel"] = k2(pc["non-author physicians pooled vs panel"])
    vals.update(phys_points(pc, pp))
    words = {a: r["panel"]["arms"][a]["words"]["mean"] for a in ARMS}
    for a, w in words.items():
        vals[f"words.{a}"] = f"{w:.0f}"
    return vals


def read_canon():
    out = {}
    for line in CANON.read_text().splitlines():
        m = re.match(r"^\| `([^`]+)` \| (.+?) \|$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def main():
    s = from_s1()
    try:
        j = from_json()
    except FileNotFoundError:
        j = None
        print("results/ not found: comparing CANONICAL_NUMBERS_v2.md with S1 Data only")
    if "--write" in sys.argv:
        assert j is not None, "Cannot --write without results/"
        head = CANON.read_text().split("<!-- v2 tables -->")[0] if CANON.exists() else ""
        body = ["<!-- v2 tables -->", "", "| Key | Value |", "|---|---|"] + [f"| `{k}` | {v} |" for k, v in j.items()]
        CANON.write_text(head + "\n".join(body) + "\n")
        print(f"wrote {len(j)} keys")
    c = read_canon()
    bad = []
    for k, v in c.items():
        if j is not None and v != j.get(k):
            bad.append((k, v, j.get(k), "analysis JSON"))
        if k in s and s[k] != v:
            bad.append((k, v, s[k], "S1 Data"))
    print(f"{len(c)} canonical keys; {sum(k in s for k in c)} re-derived from public S1 Data; {len(bad)} mismatches")
    for b in bad:
        print("MISMATCH", *b, sep=" | ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

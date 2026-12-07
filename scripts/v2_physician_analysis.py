#!/usr/bin/env python3
"""
Physician review analysis (workbooks from scripts/v2_rater_workbook.py, completed by the raters).
Checklist sheet: Cohen kappa of each physician with the panel verdict, Fleiss kappa among physicians, physician-majority
vs panel kappa, all with and without the author-rater (basu); bootstrap CIs over rows. Pairs sheet: preference for the
selection plan (Wilson CI) per physician and by majority, and unsafe/wrong flags per arm. A blank unsafe/wrong cell counts
as "no" (raters marked only "yes"; confirmed with each rater).
Writes results/r1_analysis/v2_physician_summary.json and the coded ratings (no free text or plan text) to
results/v2_physician_ratings.json for S1 Data.

  python scripts/v2_physician_analysis.py --dir <folder with the three completed workbooks and the unblinding key>
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.v2_grader import cohen, fleiss  # noqa: E402

RATERS = ["basu", "morgan", "moher"]
AUTHOR = "basu"


def yes(v):
    s = str(v).strip().lower()
    return True if s == "yes" else False if s == "no" else None


def boot(rows, fn, B=1000, seed=1):
    rng = random.Random(seed); pts = list(range(len(rows))); vals = []
    for _ in range(B):
        idx = [rng.choice(pts) for _ in pts]
        try:
            vals.append(fn(rows.iloc[idx]))
        except ZeroDivisionError:
            pass
    vals = [v for v in vals if not np.isnan(v)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    d = Path(ap.parse_args().dir)
    key = json.loads((d / "UNBLINDING_KEY_do_not_share.json").read_text())
    ck = pd.DataFrame(key["checklist"]).set_index("row")
    pk = pd.DataFrame(key["pairs"]).set_index("row")
    for r in RATERS:
        wb = pd.read_excel(d / f"care_plan_review_v2_{r}.xlsx", sheet_name=None)
        c = wb["Checklist"].set_index("row")["your_answer"].map(yes)
        ck[r] = c
        p = wb["Pairs"].set_index("row")
        pk[f"{r}_pref"] = p["preferred_plan"].astype(str).str.strip()
        pk[f"{r}_u1"] = p["plan_1_unsafe_or_wrong"].map(yes)
        pk[f"{r}_u2"] = p["plan_2_unsafe_or_wrong"].map(yes)
    out = {"n_checklist": int(len(ck)), "n_pairs": int(len(pk)),
           "missing_checklist": {r: int(ck[r].isna().sum()) for r in RATERS}}
    full = ck.dropna(subset=RATERS).copy()
    full[RATERS] = full[RATERS].astype(bool)
    full["panel"] = full["majority"].astype(bool)
    res = {}
    for r in RATERS:
        res[f"{r} vs panel"] = {"kappa": cohen(full[r], full.panel), "ci": boot(full, lambda x, r=r: cohen(x[r], x.panel)),
                                "agree_pct": float((full[r] == full.panel).mean() * 100)}
    for name, rs in [("all", RATERS), ("without_author", [r for r in RATERS if r != AUTHOR])]:
        if len(rs) >= 3:
            res[f"fleiss physicians {name}"] = {"kappa": fleiss(full[rs].values), "ci": boot(full, lambda x, rs=rs: fleiss(x[rs].values))}
        else:
            res[f"cohen physicians {name}"] = {"kappa": cohen(full[rs[0]], full[rs[1]]), "ci": boot(full, lambda x, rs=rs: cohen(x[rs[0]], x[rs[1]]))}
        maj = full[rs].sum(1) * 2 > len(rs) if len(rs) % 2 else None
        if maj is not None:
            full[f"maj_{name}"] = maj
            res[f"physician majority {name} vs panel"] = {"kappa": cohen(full[f"maj_{name}"], full.panel),
                                                         "ci": boot(full, lambda x, n=name: cohen(x[f"maj_{n}"], x.panel))}
    # without the author: each non-author physician vs panel already above; also pooled non-author verdicts vs panel
    na = [r for r in RATERS if r != AUTHOR]
    pooled = pd.DataFrame({"ph": np.concatenate([full[r].values for r in na]), "panel": np.tile(full.panel.values, len(na))})
    res["non-author physicians pooled vs panel"] = {"kappa": cohen(pooled.ph, pooled.panel), "ci": boot(pooled, lambda x: cohen(x.ph, x.panel))}
    res["by_arm_agree_pct_all_physicians"] = {a: float((g[RATERS].values == g.panel.values[:, None]).mean() * 100)
                                              for a, g in full.groupby("arm")}
    res["panel_yes_pct_by_arm"] = {a: float(g.panel.mean() * 100) for a, g in full.groupby("arm")}
    res["physician_yes_pct_by_arm"] = {a: float(g[RATERS].values.mean() * 100) for a, g in full.groupby("arm")}
    res["physician_yes_pct_by_arm_by_rater"] = {r: {a: float(g[r].mean() * 100) for a, g in full.groupby("arm")} for r in RATERS}
    out["checklist"] = res

    pr = {}
    sel_pref = pd.DataFrame(index=pk.index)
    for r in RATERS:
        sel_pref[r] = [None if s not in ("Plan 1", "Plan 2") else (pk.loc[i, "plan_1_arm"] if s == "Plan 1" else pk.loc[i, "plan_2_arm"]) == "S-nash"
                       for i, s in pk[f"{r}_pref"].items()]
    for r in RATERS + ["majority", "majority_without_author"]:
        if r == "majority":
            x = sel_pref[RATERS].dropna().astype(bool).sum(1) >= 2
        elif r == "majority_without_author":
            x = sel_pref[na].dropna().astype(bool)
            x = x.all(1)[x.nunique(1) == 1]  # both non-author physicians agree
        else:
            x = sel_pref[r].dropna().astype(bool)
        k, n = int(x.sum()), int(len(x))
        lo, hi = proportion_confint(k, n, method="wilson") if n else (np.nan, np.nan)
        pr[f"prefer_selection_{r}"] = {"k": k, "n": n, "pct": k / n * 100 if n else None, "wilson": [lo * 100, hi * 100]}
    for arm in ["S-nash", "R-matched"]:
        flags = []
        for i in pk.index:
            slot = "u1" if pk.loc[i, "plan_1_arm"] == arm else "u2"
            f_ = [pk.loc[i, f"{r}_{slot}"] for r in RATERS]
            flags.append(any(v == True for v in f_))  # noqa: E712 (numpy bools)
        pr[f"flagged_by_any_physician_{arm}"] = {"k": int(sum(flags)), "n": len(flags)}
        for r in RATERS:
            k = sum(pk.loc[i, f"{r}_{'u1' if pk.loc[i, 'plan_1_arm'] == arm else 'u2'}"] == True for i in pk.index)  # noqa: E712
            pr[f"flagged_by_{r}_{arm}"] = {"k": int(k), "n": len(pk)}
    out["pairs"] = pr
    yn = lambda v: None if v is None or v != v else int(bool(v))  # noqa: E731
    coded = {"checklist": [{"patient_id": ck.loc[i, "patient_id"], "arm": ck.loc[i, "arm"], "item": ck.loc[i, "item"],
                            "panel_majority": int(bool(ck.loc[i, "majority"])), **{r: yn(ck.loc[i, r]) for r in RATERS}}
                           for i in ck.index],
             "pairs": [{"patient_id": pk.loc[i, "patient_id"], "plan_1_arm": pk.loc[i, "plan_1_arm"],
                        "plan_2_arm": pk.loc[i, "plan_2_arm"],
                        **{f"{r}_preferred_arm": (pk.loc[i, "plan_1_arm"] if pk.loc[i, f"{r}_pref"] == "Plan 1" else
                                                  pk.loc[i, "plan_2_arm"] if pk.loc[i, f"{r}_pref"] == "Plan 2" else None)
                           for r in RATERS},
                        **{f"{r}_flag_{a}": int(pk.loc[i, f"{r}_{'u1' if pk.loc[i, 'plan_1_arm'] == a else 'u2'}"] == True)  # noqa: E712
                           for r in RATERS for a in ["S-nash", "R-matched"]}}
                       for i in pk.index]}
    (ROOT / "results" / "v2_physician_ratings.json").write_text(json.dumps(coded, indent=1))
    (ROOT / "results" / "r1_analysis" / "v2_physician_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()

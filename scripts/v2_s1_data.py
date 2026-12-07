#!/usr/bin/env python3
"""
S1 Data (public minimal data set): grading-panel votes for every (patient, arm, checklist item),
race-swap votes, overall-score judge results, and patient subgroup variables. Patients carry random
study numbers; no plan text, patient context, dates, or source identifiers are written. The mapping
from study number to patient is saved under results/ (gitignored) and is never released.

  python scripts/v2_s1_data.py --out <revision_1/supplement/S1_Data>
"""

import argparse
import json
import random
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
PANEL_FILES = {"original": ["v2_final_panel.jsonl", "v2_final_matchedR_panel.jsonl", "v1final_panel.jsonl"],
               "race_swap": ["v2_final_race_panel.jsonl"]}


def load(fname):
    return [json.loads(l) for l in (R / fname).read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    ids = (ROOT / "data" / "r1_patient_ids.txt").read_text().split()
    nums = list(range(1, len(ids) + 1))
    random.Random(20261023).shuffle(nums)
    sid = {p: f"P{n:03d}" for p, n in zip(ids, nums)}
    (R / "s1_study_id_map_do_not_release.json").write_text(json.dumps(sid))

    rows = []
    for cond, files in PANEL_FILES.items():
        for f in files:
            for r in load(f):
                rows.append({"study_id": sid[r["patient_id"]], "condition": cond, "arm": r["arm"], "item": r["item"],
                             "domain": r["domain"], "held_out": int(r["eval_only"]),
                             **{f"vote_{k}": int(v) for k, v in r["votes"].items()}, "panel_majority": int(r["majority"])})
    votes = pd.DataFrame(rows).sort_values(["condition", "study_id", "arm", "item"])

    c = pd.read_parquet(ROOT / "data" / "real_cohort_analytic.parquet").set_index("patient_id").loc[ids]
    race = c["race_ethnicity"].astype(str)
    pts = pd.DataFrame({"study_id": [sid[p] for p in ids],
                        "race_ethnicity_3": np.where(race.str.contains("Black"), "Black",
                                                     np.where(race == "White", "White", "Other or unknown")),
                        "state": c["state"].astype(str).values,
                        "any_social_need": (c["sdoh_count"] >= 1).astype(int).values,
                        "social_needs_count_3": pd.cut(c["sdoh_count"], [-1, 0, 1, 99], labels=["0", "1", "2+"]).astype(str).values,
                        "race_swap_run": [int(("Black" in r) or r == "White") for r in race]}).sort_values("study_id")

    tables = {"S1_votes.csv": votes, "S1_patients.csv": pts}
    hol = sorted(R.glob("v2_holistic_shard*of4.jsonl"))
    if hol:
        h = pd.DataFrame([json.loads(l) for f in hol for l in f.read_text().splitlines() if l.strip()])
        h["study_id"] = h["patient_id"].map(sid)
        tables["S1_overall_score_judges.csv"] = h.drop(columns="patient_id")[
            ["study_id", "arm", "judge", "safety", "efficiency", "equity", "composite"]].sort_values(["study_id", "arm", "judge"])

    phys = R / "v2_physician_ratings.json"
    if phys.exists():
        pj = json.loads(phys.read_text())
        rn = {"basu": "physician_1_author", "morgan": "physician_2", "moher": "physician_3"}
        pc = pd.DataFrame(pj["checklist"])
        pc["study_id"] = pc["patient_id"].map(sid)
        tables["S1_physician_checklist.csv"] = pc.rename(columns=rn)[
            ["study_id", "arm", "item", "panel_majority", *rn.values()]].sort_values(["study_id", "arm", "item"])
        pp = pd.DataFrame(pj["pairs"])
        pp["study_id"] = pp["patient_id"].map(sid)
        cols = {f"{k}_preferred_arm": f"{v}_preferred_arm" for k, v in rn.items()}
        cols |= {f"{k}_flag_{a}": f"{v}_flag_{a}" for k, v in rn.items() for a in ["S-nash", "R-matched"]}
        tables["S1_physician_pairs.csv"] = pp.rename(columns=cols)[["study_id", *cols.values()]].sort_values("study_id")

    # Leak scan: no source identifiers, no free text beyond fixed vocabularies
    cuid = re.compile(r"\b[a-z0-9]{20,}\b")
    banned = set(ids) | set(c["member_id"].astype(str)) | set(c["person_id"].astype(str))
    for name, t in tables.items():
        text = t.to_csv(index=False)
        assert not cuid.search(text), f"{name}: identifier-like token"
        assert not any(b in text for b in banned if len(b) > 5), f"{name}: source identifier"
        for col in t.columns:
            if t[col].dtype == object:
                assert t[col].nunique() <= 250, f"{name}.{col}: too many distinct strings for a coded field"
        t.to_csv(out / name, index=False)
    (out / "S1_README.txt").write_text(
        "S1 Data. Minimal data set for the manuscript.\n"
        "S1_patients.csv: one row per patient (random study number), subgroup variables used in the analyses, and whether "
        "the patient entered the race-swap audit (Black or White race recorded).\n"
        "S1_votes.csv: one row per patient, condition (original or race_swap), arm, and checklist item. Item codes match "
        "S1 Appendix Table A2. held_out = 1 if the item was never shown to the planner. vote_* = each grading model's yes (1) "
        "or no (0); panel_majority = the panel verdict.\n"
        "S1_overall_score_judges.csv: Safety, Efficiency, Equity, and Composite scores (0 to 1) from the overall-score "
        "judges for every final plan.\n"
        "S1_physician_checklist.csv: the 150 sampled plan and requirement pairs; each physician's yes (1) or no (0) and the "
        "panel verdict. physician_1_author is the author-rater (S.B.).\n"
        "S1_physician_pairs.csv: the 20 pairwise comparisons of the selection plan (S-nash) and the compute-matched rewrite "
        "(R-matched); each physician's preferred arm and unsafe-or-wrong flag (1 = flagged) for each plan. A blank flag cell "
        "in a workbook counts as not flagged.\n"
        "Arms: S-nash, S-sum, S-maxmin = exact selection under each rule; R = checker-guided rewrite (2 rounds); "
        "R-matched = checker-guided rewrite up to the selection call count; single = single draft; v1-N, v1-A, v1-B = "
        "prompt-level arms (role critiques with Nash product, role critiques with arithmetic mean, generic critiques).\n"
        "scripts/v2_analysis.py in the code repository reproduces every reported statistic from these files.\n")
    with zipfile.ZipFile(out.parent / "S1_Data.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            z.write(f, f.name)
    for name, t in tables.items():
        print(name, t.shape)


if __name__ == "__main__":
    main()

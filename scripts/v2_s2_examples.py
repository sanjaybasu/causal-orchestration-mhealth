#!/usr/bin/env python3
"""
S2 Appendix: six worked examples chosen by a fixed rule on the primary paired difference
(selection, Nash rule, minus compute-matched checker-guided rewrite, all items):
the two largest differences, the first two exact ties by patient identifier order, and the two smallest
differences. Plan text is copied verbatim; exact ages become 10-year bands. No identifiers are written.

  python scripts/v2_s2_examples.py --out <revision_1/supplement/S2_Appendix.md>
"""

import argparse
import glob
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
REQMAP = Path("/Users/sanjaybasu/waymark-local/notebooks/causal_orchestration_mhealth_submission/"
              "revision_1/checklist/requirement_map_v1.json")


def band(age: int) -> str:
    lo = age // 10 * 10
    return f"{lo} to {lo + 9} years"


def deage(text: str) -> str:
    text = re.sub(r"\b(\d{2})-year-old\b", lambda m: f"[{band(int(m.group(1)))}] old", text)
    return re.sub(r"- Age: (\d+)", lambda m: f"- Age: {band(int(m.group(1)))}", text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    d = pd.read_csv(R / "r1_analysis" / "v2_primary_paired_differences.csv").set_index("patient_id")
    d = d.sort_values("d_all", kind="mergesort")
    picks = ([("Selection higher", p) for p in d.index[-2:][::-1]]
             + [("Tie", p) for p in d[d.d_all.abs() < 0.005].sort_index().index[:2]]
             + [("Selection lower", p) for p in d.index[:2]])
    recs = {json.loads(l)["patient_id"]: json.loads(l) for f in glob.glob(str(R / "v2_final_none_shard*of3.jsonl")) for l in open(f)}
    mr = {json.loads(l)["patient_id"]: json.loads(l) for f in glob.glob(str(R / "v2_final_matchedR_shard*of3.jsonl")) for l in open(f)}
    pan = pd.concat([pd.read_json(R / f, lines=True) for f in ["v2_final_panel.jsonl", "v2_final_matchedR_panel.jsonl"]])
    rm = json.loads(REQMAP.read_text())
    req = {i["id"]: i["requirement"] for c in rm["categories"].values() for i in c["items"]}

    L = ["# S2 Appendix. Worked examples", "",
         "Six patients were chosen by a fixed rule on the primary paired difference (selection with the Nash rule minus the "
         "compute-matched checker-guided rewrite, proportion of all checklist items met): the two largest differences, the "
         "first two exact ties in study-identifier order, and the two smallest differences. Only two patients had a negative "
         "difference, so both appear. Patient profiles are the exact model input, with age shown as a 10-year band. Plan text "
         "is the exact final plan, with any restated age replaced by the same band. Dates, telephone placeholders, and "
         "clinician names inside plans were written by the models and do not refer to real people or appointments. "
         "The table under each pair gives the grading-panel verdict (majority of three models) for each checklist item; "
         "held-out items were never shown to the planner.", ""]
    for k, (kind, p) in enumerate(picks, 1):
        r = recs[p]
        sub = pan[(pan.patient_id == p) & pan.arm.isin(["S-nash", "R-matched"])]
        t = sub.pivot(index="item", columns="arm", values="majority")
        held = sub.groupby("item").eval_only.first()
        L += [f"## Example {k}. {kind} (difference {d.loc[p, 'd_all'] * 100:+.1f} percentage points)", "",
              "*Patient profile (model input).*", "", "```", deage(r["context"]).strip(), "```", "",
              "*Selection, Nash rule.*", "", "```", deage(r["arms"]["S-nash"]["plan"]).strip(), "```", "",
              "*Checker-guided rewrite, compute-matched.*", "", "```", deage(mr[p]["arms"]["R-matched"]["plan"]).strip(), "```", "",
              "| Item | Requirement | Held out | Selection | Rewrite |", "|---|---|---|---|---|"]
        for iid in t.index:
            L.append(f"| {iid} | {req[iid]} | {'yes' if held[iid] else 'no'} | {'met' if t.loc[iid, 'S-nash'] else 'not met'} | "
                     f"{'met' if t.loc[iid, 'R-matched'] else 'not met'} |")
        L.append("")
    text = "\n".join(L)
    assert not re.search(r"\b[a-z0-9]{20,}\b", text), "identifier-like token"
    assert not re.search(r"Age: \d+\n", text) and not re.search(r"\b\d{2}-year-old", text), "exact age left"
    out.write_text(text)
    print("wrote", out, len(text.split()), "words")


if __name__ == "__main__":
    main()

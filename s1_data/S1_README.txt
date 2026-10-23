S1 Data. Minimal data set for the manuscript.
S1_patients.csv: one row per patient (random study number), subgroup variables used in the analyses, and whether the patient entered the race-swap audit (Black or White race recorded).
S1_votes.csv: one row per patient, condition (original or race_swap), arm, and checklist item. Item codes match S1 Appendix Table A2. held_out = 1 if the item was never shown to the planner. vote_* = each grading model's yes (1) or no (0); panel_majority = the panel verdict.
S1_overall_score_judges.csv: Safety, Efficiency, Equity, and Composite scores (0 to 1) from the overall-score judges for every final plan.
Arms: S-nash, S-sum, S-maxmin = exact selection under each rule; R = checker-guided rewrite (2 rounds); R-matched = checker-guided rewrite up to the selection call count; single = single draft; v1-N, v1-A, v1-B = prompt-level arms (role critiques with Nash product, role critiques with arithmetic mean, generic critiques).
scripts/v2_analysis.py in the code repository reproduces every reported statistic from these files.

# CANONICAL_NUMBERS_v2 (PDIG R2, design v2)

This file is the single source of truth for every v2 number in the R2 manuscript, S1 Appendix, S2 Appendix, and response letter. Cohort and Table 1 values remain in `CANONICAL_NUMBERS_v1.md` (unchanged). `verify_canonical_v2.py` re-derives every key below from `results/r1_analysis/v2_final_analysis.json` (written by `scripts/v2_analysis.py` from the raw run and panel files) and, for every key that the public data support, independently from `supplement/S1_Data` alone. Values are percentages (proportion of checklist items met × 100) with 95% CIs (t interval across the 200 patients, or the stated subgroup denominator `n`) unless the key says otherwise. Contrasts are paired within patient, in percentage points. Ties are |difference| < 0.5 percentage points.

Key prefixes: `panel` = three-model majority; `qm` = qwen and medgemma both yes (gpt-oss, the selection checker, excluded); `race` = Black and White race swap; `compute` = calls and approximate tokens per patient.

Key prefix `phys` = blinded physician review (150 checklist verdicts, 20 pairs); κ CIs from 1,000 bootstrap samples of rows; preference intervals are Wilson. A blank unsafe-or-wrong cell counts as not flagged.

<!-- v2 tables -->

| Key | Value |
|---|---|
| `n_patients` | 200 |
| `n_panel_decisions_v2_arms` | 9090 |
| `panel.S-nash.all` | 72.6 (70.9 to 74.2) |
| `panel.S-nash.visible` | 93.9 (92.1 to 95.6) |
| `panel.S-nash.heldout` | 11.3 (8.0 to 14.6) |
| `panel.S-nash.safety` | 55.3 (53.1 to 57.5) |
| `panel.S-nash.efficiency` | 95.4 (93.5 to 97.3) |
| `panel.S-nash.equity` | 86.7 (83.5 to 89.9) |
| `panel.S-nash.mindomain` | 52.7 (50.3 to 55.2) |
| `panel.S-nash.medrec` | 20.5 (14.9 to 26.1) |
| `panel.S-nash.heldout_other` | 2.6 (0.4 to 4.7) |
| `panel.S-nash.heldout_safety` | 11.5 (8.1 to 14.9) |
| `panel.S-nash.heldout_equity` | 2.0 (-0.4 to 4.4) |
| `panel.S-sum.all` | 72.6 (70.9 to 74.3) |
| `panel.S-sum.visible` | 93.7 (92.1 to 95.4) |
| `panel.S-sum.heldout` | 11.9 (8.4 to 15.4) |
| `panel.S-sum.safety` | 55.3 (52.8 to 57.7) |
| `panel.S-sum.efficiency` | 96.1 (94.3 to 97.8) |
| `panel.S-sum.equity` | 86.8 (83.6 to 90.0) |
| `panel.S-sum.mindomain` | 52.0 (49.3 to 54.7) |
| `panel.S-sum.medrec` | 20.5 (14.9 to 26.1) |
| `panel.S-sum.heldout_other` | 3.9 (1.1 to 6.7) |
| `panel.S-sum.heldout_safety` | 12.1 (8.5 to 15.7) |
| `panel.S-sum.heldout_equity` | 2.0 (-0.4 to 4.4) |
| `panel.S-maxmin.all` | 72.6 (70.9 to 74.2) |
| `panel.S-maxmin.visible` | 93.8 (92.2 to 95.5) |
| `panel.S-maxmin.heldout` | 11.4 (8.1 to 14.7) |
| `panel.S-maxmin.safety` | 55.6 (53.5 to 57.8) |
| `panel.S-maxmin.efficiency` | 93.8 (91.5 to 96.0) |
| `panel.S-maxmin.equity` | 86.9 (83.8 to 90.0) |
| `panel.S-maxmin.mindomain` | 53.1 (50.7 to 55.5) |
| `panel.S-maxmin.medrec` | 20.5 (14.9 to 26.1) |
| `panel.S-maxmin.heldout_other` | 2.6 (0.4 to 4.7) |
| `panel.S-maxmin.heldout_safety` | 11.6 (8.2 to 15.1) |
| `panel.S-maxmin.heldout_equity` | 2.0 (-0.4 to 4.4) |
| `panel.R-matched.all` | 48.0 (45.9 to 50.1) |
| `panel.R-matched.visible` | 59.4 (57.1 to 61.8) |
| `panel.R-matched.heldout` | 15.3 (11.5 to 19.2) |
| `panel.R-matched.safety` | 37.1 (33.6 to 40.7) |
| `panel.R-matched.efficiency` | 85.6 (82.1 to 89.1) |
| `panel.R-matched.equity` | 28.8 (24.8 to 32.8) |
| `panel.R-matched.mindomain` | 16.7 (13.9 to 19.5) |
| `panel.R-matched.medrec` | 26.5 (20.3 to 32.7) |
| `panel.R-matched.heldout_other` | 2.6 (0.4 to 4.9) |
| `panel.R-matched.heldout_safety` | 16.3 (12.1 to 20.4) |
| `panel.R-matched.heldout_equity` | 3.9 (-0.3 to 8.0) |
| `panel.R.all` | 47.2 (45.1 to 49.3) |
| `panel.R.visible` | 57.7 (55.3 to 60.1) |
| `panel.R.heldout` | 17.4 (13.4 to 21.3) |
| `panel.R.safety` | 39.1 (35.7 to 42.5) |
| `panel.R.efficiency` | 82.6 (78.7 to 86.5) |
| `panel.R.equity` | 27.6 (23.8 to 31.5) |
| `panel.R.mindomain` | 17.0 (14.2 to 19.9) |
| `panel.R.medrec` | 31.0 (24.5 to 37.5) |
| `panel.R.heldout_other` | 1.7 (-0.3 to 3.7) |
| `panel.R.heldout_safety` | 19.0 (14.8 to 23.3) |
| `panel.R.heldout_equity` | 0.0 (0.0 to 0.0) |
| `panel.single.all` | 28.8 (27.2 to 30.4) |
| `panel.single.visible` | 32.4 (31.0 to 33.9) |
| `panel.single.heldout` | 18.5 (14.8 to 22.3) |
| `panel.single.safety` | 15.2 (12.6 to 17.9) |
| `panel.single.efficiency` | 81.7 (78.0 to 85.5) |
| `panel.single.equity` | 7.2 (5.2 to 9.3) |
| `panel.single.mindomain` | 2.6 (1.5 to 3.8) |
| `panel.single.medrec` | 37.0 (30.3 to 43.7) |
| `panel.single.heldout_other` | 0.1 (-0.1 to 0.3) |
| `panel.single.heldout_safety` | 21.1 (16.9 to 25.3) |
| `panel.single.heldout_equity` | 0.0 (0.0 to 0.0) |
| `panel.v1-N.all` | 39.3 (37.0 to 41.6) |
| `panel.v1-N.visible` | 39.8 (37.2 to 42.3) |
| `panel.v1-N.heldout` | 38.3 (33.2 to 43.3) |
| `panel.v1-N.safety` | 29.6 (26.7 to 32.4) |
| `panel.v1-N.efficiency` | 71.2 (66.6 to 75.9) |
| `panel.v1-N.equity` | 32.0 (26.9 to 37.0) |
| `panel.v1-N.mindomain` | 13.5 (10.9 to 16.1) |
| `panel.v1-N.medrec` | 62.5 (55.7 to 69.3) |
| `panel.v1-N.heldout_other` | 5.1 (2.3 to 7.9) |
| `panel.v1-N.heldout_safety` | 45.2 (39.6 to 50.9) |
| `panel.v1-N.heldout_equity` | 5.8 (1.0 to 10.6) |
| `panel.v1-A.all` | 40.4 (38.0 to 42.8) |
| `panel.v1-A.visible` | 40.4 (38.1 to 42.8) |
| `panel.v1-A.heldout` | 40.7 (35.7 to 45.7) |
| `panel.v1-A.safety` | 29.4 (26.6 to 32.2) |
| `panel.v1-A.efficiency` | 74.2 (70.0 to 78.4) |
| `panel.v1-A.equity` | 33.3 (28.2 to 38.3) |
| `panel.v1-A.mindomain` | 15.1 (12.4 to 17.8) |
| `panel.v1-A.medrec` | 64.0 (57.3 to 70.7) |
| `panel.v1-A.heldout_other` | 4.9 (2.3 to 7.5) |
| `panel.v1-A.heldout_safety` | 47.0 (41.4 to 52.5) |
| `panel.v1-A.heldout_equity` | 5.3 (0.2 to 10.4) |
| `panel.v1-B.all` | 32.9 (30.5 to 35.3) |
| `panel.v1-B.visible` | 36.2 (33.6 to 38.9) |
| `panel.v1-B.heldout` | 23.5 (18.9 to 28.2) |
| `panel.v1-B.safety` | 21.6 (18.8 to 24.4) |
| `panel.v1-B.efficiency` | 63.1 (57.9 to 68.3) |
| `panel.v1-B.equity` | 27.3 (22.6 to 32.0) |
| `panel.v1-B.mindomain` | 8.8 (6.6 to 11.0) |
| `panel.v1-B.medrec` | 37.0 (30.3 to 43.7) |
| `panel.v1-B.heldout_other` | 2.7 (0.8 to 4.6) |
| `panel.v1-B.heldout_safety` | 27.0 (21.7 to 32.2) |
| `panel.v1-B.heldout_equity` | 4.2 (-0.1 to 8.5) |
| `panel.S-nash - R-matched.all` | 24.6 (22.4 to 26.7) |
| `panel.S-nash - R-matched.heldout` | -4.0 (-8.5 to 0.5) |
| `panel.S-nash - R-matched.safety` | 18.2 (14.3 to 22.0) |
| `panel.S-nash - R-matched.efficiency` | 9.8 (6.5 to 13.1) |
| `panel.S-nash - R-matched.equity` | 57.9 (52.6 to 63.3) |
| `panel.S-nash - R-matched.mindomain` | 36.0 (32.3 to 39.7) |
| `panel.S-nash - R-matched.medrec` | -6.0 (-13.3 to 1.3) |
| `panel.S-nash - R-matched.heldout_other` | -0.0 (-2.4 to 2.3) |
| `panel.S-nash - R-matched.higher/same/lower` | 178/20/2 |
| `panel.S-nash - R.all` | 25.4 (23.3 to 27.4) |
| `panel.S-nash - R.heldout` | -6.0 (-10.6 to -1.4) |
| `panel.S-nash - R.safety` | 16.2 (12.5 to 19.8) |
| `panel.S-nash - R.efficiency` | 12.8 (9.2 to 16.4) |
| `panel.S-nash - R.equity` | 59.1 (54.0 to 64.2) |
| `panel.S-nash - R.mindomain` | 35.7 (32.2 to 39.2) |
| `panel.S-nash - R.medrec` | -10.5 (-17.9 to -3.1) |
| `panel.S-nash - R.heldout_other` | 0.9 (-1.2 to 3.0) |
| `panel.S-nash - R.higher/same/lower` | 180/18/2 |
| `panel.S-nash - single.all` | 43.8 (42.0 to 45.6) |
| `panel.S-nash - single.heldout` | -7.2 (-11.9 to -2.4) |
| `panel.S-nash - single.safety` | 40.1 (36.7 to 43.4) |
| `panel.S-nash - single.efficiency` | 13.7 (10.2 to 17.1) |
| `panel.S-nash - single.equity` | 79.5 (75.4 to 83.6) |
| `panel.S-nash - single.mindomain` | 50.1 (47.4 to 52.8) |
| `panel.S-nash - single.medrec` | -16.5 (-24.3 to -8.7) |
| `panel.S-nash - single.heldout_other` | 2.5 (0.3 to 4.6) |
| `panel.S-nash - single.higher/same/lower` | 200/0/0 |
| `panel.S-nash - v1-B.all` | 39.6 (37.2 to 42.1) |
| `panel.S-nash - v1-B.heldout` | -12.2 (-17.6 to -6.7) |
| `panel.S-nash - v1-B.safety` | 33.7 (30.4 to 37.0) |
| `panel.S-nash - v1-B.efficiency` | 32.3 (27.0 to 37.7) |
| `panel.S-nash - v1-B.equity` | 59.4 (54.0 to 64.8) |
| `panel.S-nash - v1-B.mindomain` | 43.9 (40.9 to 47.0) |
| `panel.S-nash - v1-B.medrec` | -16.5 (-24.7 to -8.3) |
| `panel.S-nash - v1-B.heldout_other` | -0.1 (-2.9 to 2.6) |
| `panel.S-nash - v1-B.higher/same/lower` | 194/5/1 |
| `panel.S-nash - v1-N.all` | 33.2 (31.0 to 35.5) |
| `panel.S-nash - v1-N.heldout` | -26.9 (-32.9 to -21.0) |
| `panel.S-nash - v1-N.safety` | 25.7 (22.4 to 29.1) |
| `panel.S-nash - v1-N.efficiency` | 24.2 (19.6 to 28.8) |
| `panel.S-nash - v1-N.equity` | 54.7 (49.4 to 60.0) |
| `panel.S-nash - v1-N.mindomain` | 39.2 (35.8 to 42.6) |
| `panel.S-nash - v1-N.medrec` | -42.0 (-50.7 to -33.3) |
| `panel.S-nash - v1-N.heldout_other` | -2.5 (-5.6 to 0.5) |
| `panel.S-nash - v1-N.higher/same/lower` | 187/13/0 |
| `panel.S-nash - S-sum.all` | -0.0 (-0.5 to 0.4) |
| `panel.S-nash - S-sum.heldout` | -0.6 (-1.4 to 0.2) |
| `panel.S-nash - S-sum.safety` | 0.0 (-0.9 to 1.0) |
| `panel.S-nash - S-sum.efficiency` | -0.7 (-1.5 to 0.1) |
| `panel.S-nash - S-sum.equity` | -0.1 (-0.7 to 0.5) |
| `panel.S-nash - S-sum.mindomain` | 0.7 (-0.2 to 1.6) |
| `panel.S-nash - S-sum.medrec` | 0.0 (-1.4 to 1.4) |
| `panel.S-nash - S-sum.heldout_other` | -1.3 (-3.2 to 0.5) |
| `panel.S-nash - S-sum.higher/same/lower` | 10/178/12 |
| `panel.S-nash - S-maxmin.all` | 0.0 (-0.5 to 0.5) |
| `panel.S-nash - S-maxmin.heldout` | -0.1 (-1.1 to 1.0) |
| `panel.S-nash - S-maxmin.safety` | -0.3 (-1.3 to 0.6) |
| `panel.S-nash - S-maxmin.efficiency` | 1.7 (0.6 to 2.7) |
| `panel.S-nash - S-maxmin.equity` | -0.2 (-0.8 to 0.5) |
| `panel.S-nash - S-maxmin.mindomain` | -0.4 (-1.3 to 0.5) |
| `panel.S-nash - S-maxmin.medrec` | 0.0 (-2.0 to 2.0) |
| `panel.S-nash - S-maxmin.heldout_other` | 0.0 (-1.9 to 1.9) |
| `panel.S-nash - S-maxmin.higher/same/lower` | 12/175/13 |
| `panel.R-matched - R.all` | 0.8 (-1.8 to 3.4) |
| `panel.R-matched - R.heldout` | -2.0 (-6.5 to 2.5) |
| `panel.R-matched - R.safety` | -2.0 (-6.5 to 2.5) |
| `panel.R-matched - R.efficiency` | 3.0 (-1.1 to 7.0) |
| `panel.R-matched - R.equity` | 1.1 (-3.4 to 5.7) |
| `panel.R-matched - R.mindomain` | -0.3 (-3.7 to 3.1) |
| `panel.R-matched - R.medrec` | -4.5 (-11.8 to 2.8) |
| `panel.R-matched - R.heldout_other` | 1.0 (-1.2 to 3.1) |
| `panel.R-matched - R.higher/same/lower` | 75/60/65 |
| `panel.R - single.all` | 18.4 (16.2 to 20.7) |
| `panel.R - single.heldout` | -1.2 (-6.4 to 4.0) |
| `panel.R - single.safety` | 23.9 (19.8 to 28.0) |
| `panel.R - single.efficiency` | 0.9 (-3.2 to 4.9) |
| `panel.R - single.equity` | 20.4 (16.3 to 24.5) |
| `panel.R - single.mindomain` | 14.4 (11.5 to 17.2) |
| `panel.R - single.medrec` | -6.0 (-14.2 to 2.2) |
| `panel.R - single.heldout_other` | 1.6 (-0.4 to 3.6) |
| `panel.R - single.higher/same/lower` | 155/39/6 |
| `panel.v1-N - v1-B.all` | 6.4 (3.5 to 9.3) |
| `panel.v1-N - v1-B.heldout` | 14.8 (8.4 to 21.2) |
| `panel.v1-N - v1-B.safety` | 8.0 (4.3 to 11.6) |
| `panel.v1-N - v1-B.efficiency` | 8.1 (1.8 to 14.5) |
| `panel.v1-N - v1-B.equity` | 4.7 (-2.4 to 11.7) |
| `panel.v1-N - v1-B.mindomain` | 4.7 (1.5 to 7.9) |
| `panel.v1-N - v1-B.medrec` | 25.5 (15.7 to 35.3) |
| `panel.v1-N - v1-B.heldout_other` | 2.4 (-0.8 to 5.6) |
| `panel.v1-N - v1-B.higher/same/lower` | 99/52/49 |
| `panel.v1-A - v1-N.all` | 1.1 (-1.6 to 3.7) |
| `panel.v1-A - v1-N.heldout` | 2.4 (-3.0 to 7.9) |
| `panel.v1-A - v1-N.safety` | -0.1 (-3.5 to 3.2) |
| `panel.v1-A - v1-N.efficiency` | 3.0 (-2.6 to 8.6) |
| `panel.v1-A - v1-N.equity` | 1.3 (-5.3 to 7.9) |
| `panel.v1-A - v1-N.mindomain` | 1.6 (-2.1 to 5.2) |
| `panel.v1-A - v1-N.medrec` | 1.5 (-6.9 to 9.9) |
| `panel.v1-A - v1-N.heldout_other` | -0.2 (-3.2 to 2.8) |
| `panel.v1-A - v1-N.higher/same/lower` | 71/61/68 |
| `panel.S-nash.equity_u4` | 93.0 (89.4 to 96.6) |
| `panel.R-matched.equity_u4` | 10.0 (5.8 to 14.2) |
| `panel.S-nash - R-matched.equity_u4` | 83.0 (77.6 to 88.4) |
| `equity_sub.equity_u4.n` | 200 |
| `panel.S-nash.equity_ma3` | 93.8 (88.8 to 98.7) |
| `panel.R-matched.equity_ma3` | 61.5 (51.5 to 71.4) |
| `panel.S-nash - R-matched.equity_ma3` | 32.3 (21.9 to 42.7) |
| `equity_sub.equity_ma3.n` | 96 |
| `panel.S-nash.equity_non_u4` | 81.0 (77.0 to 85.1) |
| `panel.R-matched.equity_non_u4` | 57.2 (50.5 to 63.8) |
| `panel.S-nash - R-matched.equity_non_u4` | 23.9 (17.2 to 30.5) |
| `equity_sub.equity_non_u4.n` | 135 |
| `panel.S-nash.equity_need_specific` | 55.6 (51.5 to 59.7) |
| `panel.R-matched.equity_need_specific` | 45.0 (40.2 to 49.7) |
| `panel.S-nash - R-matched.equity_need_specific` | 10.6 (6.1 to 15.2) |
| `equity_sub.equity_need_specific.n` | 60 |
| `panel.S-nash.equity_need_specific_visible` | 86.5 (81.0 to 92.1) |
| `panel.R-matched.equity_need_specific_visible` | 68.9 (62.3 to 75.5) |
| `panel.S-nash - R-matched.equity_need_specific_visible` | 17.6 (10.8 to 24.4) |
| `equity_sub.equity_need_specific_visible.n` | 59 |
| `panel.S-nash.equity_need_specific_heldout` | 2.0 (-0.4 to 4.4) |
| `panel.R-matched.equity_need_specific_heldout` | 3.9 (-0.3 to 8.0) |
| `panel.S-nash - R-matched.equity_need_specific_heldout` | -1.9 (-6.8 to 3.0) |
| `equity_sub.equity_need_specific_heldout.n` | 60 |
| `qm.S-nash.all` | 69.6 (67.9 to 71.3) |
| `qm.S-nash.visible` | 91.7 (89.7 to 93.7) |
| `qm.S-nash.heldout` | 6.0 (3.6 to 8.4) |
| `qm.S-nash.safety` | 51.7 (49.8 to 53.6) |
| `qm.S-nash.efficiency` | 91.5 (88.3 to 94.6) |
| `qm.S-nash.equity` | 85.8 (82.5 to 89.2) |
| `qm.S-nash.mindomain` | 47.6 (45.1 to 50.1) |
| `qm.S-nash.medrec` | 11.5 (7.0 to 16.0) |
| `qm.S-nash.heldout_other` | 1.4 (-0.1 to 3.0) |
| `qm.S-nash.heldout_safety` | 6.0 (3.6 to 8.5) |
| `qm.S-nash.heldout_equity` | 1.2 (-0.6 to 3.0) |
| `qm.S-sum.all` | 69.7 (68.0 to 71.3) |
| `qm.S-sum.visible` | 91.6 (89.7 to 93.6) |
| `qm.S-sum.heldout` | 6.4 (3.9 to 9.0) |
| `qm.S-sum.safety` | 51.5 (49.4 to 53.6) |
| `qm.S-sum.efficiency` | 92.3 (89.4 to 95.3) |
| `qm.S-sum.equity` | 86.0 (82.7 to 89.4) |
| `qm.S-sum.mindomain` | 47.1 (44.5 to 49.7) |
| `qm.S-sum.medrec` | 11.0 (6.6 to 15.4) |
| `qm.S-sum.heldout_other` | 2.6 (0.4 to 4.7) |
| `qm.S-sum.heldout_safety` | 6.1 (3.6 to 8.7) |
| `qm.S-sum.heldout_equity` | 2.0 (-0.4 to 4.4) |
| `qm.S-maxmin.all` | 69.6 (67.9 to 71.3) |
| `qm.S-maxmin.visible` | 91.6 (89.7 to 93.6) |
| `qm.S-maxmin.heldout` | 6.3 (3.7 to 8.8) |
| `qm.S-maxmin.safety` | 52.1 (50.2 to 53.9) |
| `qm.S-maxmin.efficiency` | 90.1 (86.9 to 93.3) |
| `qm.S-maxmin.equity` | 86.0 (82.7 to 89.2) |
| `qm.S-maxmin.mindomain` | 48.4 (46.0 to 50.8) |
| `qm.S-maxmin.medrec` | 11.0 (6.6 to 15.4) |
| `qm.S-maxmin.heldout_other` | 2.2 (0.2 to 4.3) |
| `qm.S-maxmin.heldout_safety` | 6.1 (3.6 to 8.7) |
| `qm.S-maxmin.heldout_equity` | 1.2 (-0.6 to 3.0) |
| `qm.R-matched.all` | 41.9 (39.7 to 44.1) |
| `qm.R-matched.visible` | 53.9 (51.3 to 56.5) |
| `qm.R-matched.heldout` | 7.4 (4.5 to 10.4) |
| `qm.R-matched.safety` | 29.0 (25.6 to 32.4) |
| `qm.R-matched.efficiency` | 79.4 (75.0 to 83.9) |
| `qm.R-matched.equity` | 26.3 (22.4 to 30.2) |
| `qm.R-matched.mindomain` | 13.0 (10.6 to 15.5) |
| `qm.R-matched.medrec` | 12.5 (7.9 to 17.1) |
| `qm.R-matched.heldout_other` | 1.2 (-0.3 to 2.8) |
| `qm.R-matched.heldout_safety` | 8.4 (5.1 to 11.7) |
| `qm.R-matched.heldout_equity` | 0.6 (-0.6 to 1.7) |
| `qm.R.all` | 42.2 (40.2 to 44.2) |
| `qm.R.visible` | 53.3 (50.8 to 55.7) |
| `qm.R.heldout` | 10.4 (7.0 to 13.9) |
| `qm.R.safety` | 30.8 (27.6 to 34.0) |
| `qm.R.efficiency` | 79.7 (75.4 to 84.0) |
| `qm.R.equity` | 25.5 (21.6 to 29.3) |
| `qm.R.mindomain` | 12.0 (9.6 to 14.3) |
| `qm.R.medrec` | 16.5 (11.3 to 21.7) |
| `qm.R.heldout_other` | 1.0 (-0.5 to 2.5) |
| `qm.R.heldout_safety` | 11.9 (7.9 to 15.8) |
| `qm.R.heldout_equity` | 0.0 (0.0 to 0.0) |
| `qm.single.all` | 25.0 (23.7 to 26.3) |
| `qm.single.visible` | 31.3 (29.8 to 32.7) |
| `qm.single.heldout` | 7.0 (4.4 to 9.7) |
| `qm.single.safety` | 9.3 (7.2 to 11.3) |
| `qm.single.efficiency` | 80.2 (76.4 to 84.0) |
| `qm.single.equity` | 5.9 (4.1 to 7.7) |
| `qm.single.mindomain` | 1.8 (0.9 to 2.7) |
| `qm.single.medrec` | 14.5 (9.6 to 19.4) |
| `qm.single.heldout_other` | 0.1 (-0.1 to 0.3) |
| `qm.single.heldout_safety` | 8.8 (5.6 to 12.0) |
| `qm.single.heldout_equity` | 0.0 (0.0 to 0.0) |
| `qm.v1-N.all` | 35.8 (33.5 to 38.2) |
| `qm.v1-N.visible` | 37.4 (34.9 to 40.0) |
| `qm.v1-N.heldout` | 31.4 (26.3 to 36.5) |
| `qm.v1-N.safety` | 26.0 (23.1 to 28.9) |
| `qm.v1-N.efficiency` | 66.2 (61.3 to 71.2) |
| `qm.v1-N.equity` | 30.2 (25.2 to 35.1) |
| `qm.v1-N.mindomain` | 11.8 (9.4 to 14.3) |
| `qm.v1-N.medrec` | 51.5 (44.5 to 58.5) |
| `qm.v1-N.heldout_other` | 3.4 (1.1 to 5.8) |
| `qm.v1-N.heldout_safety` | 37.7 (32.0 to 43.4) |
| `qm.v1-N.heldout_equity` | 1.7 (-0.7 to 4.0) |
| `qm.v1-A.all` | 36.9 (34.5 to 39.3) |
| `qm.v1-A.visible` | 38.5 (36.1 to 40.9) |
| `qm.v1-A.heldout` | 32.7 (27.6 to 37.8) |
| `qm.v1-A.safety` | 25.2 (22.3 to 28.1) |
| `qm.v1-A.efficiency` | 70.0 (65.6 to 74.4) |
| `qm.v1-A.equity` | 32.3 (27.2 to 37.4) |
| `qm.v1-A.mindomain` | 12.9 (10.3 to 15.4) |
| `qm.v1-A.medrec` | 50.0 (43.0 to 57.0) |
| `qm.v1-A.heldout_other` | 3.3 (1.2 to 5.4) |
| `qm.v1-A.heldout_safety` | 37.9 (32.2 to 43.6) |
| `qm.v1-A.heldout_equity` | 1.4 (-0.6 to 3.4) |
| `qm.v1-B.all` | 28.9 (26.6 to 31.2) |
| `qm.v1-B.visible` | 33.2 (30.5 to 36.0) |
| `qm.v1-B.heldout` | 16.3 (12.0 to 20.5) |
| `qm.v1-B.safety` | 17.2 (14.7 to 19.7) |
| `qm.v1-B.efficiency` | 56.1 (50.6 to 61.6) |
| `qm.v1-B.equity` | 25.9 (21.3 to 30.6) |
| `qm.v1-B.mindomain` | 7.1 (5.2 to 8.9) |
| `qm.v1-B.medrec` | 24.5 (18.5 to 30.5) |
| `qm.v1-B.heldout_other` | 2.4 (0.5 to 4.2) |
| `qm.v1-B.heldout_safety` | 18.8 (14.0 to 23.5) |
| `qm.v1-B.heldout_equity` | 3.3 (-0.7 to 7.4) |
| `qm.S-nash - R-matched.all` | 27.7 (25.4 to 29.9) |
| `qm.S-nash - R-matched.heldout` | -1.4 (-5.0 to 2.1) |
| `qm.S-nash - R-matched.safety` | 22.7 (19.1 to 26.3) |
| `qm.S-nash - R-matched.efficiency` | 12.0 (7.3 to 16.7) |
| `qm.S-nash - R-matched.equity` | 59.6 (54.2 to 65.0) |
| `qm.S-nash - R-matched.mindomain` | 34.6 (31.2 to 38.0) |
| `qm.S-nash - R-matched.medrec` | -1.0 (-6.6 to 4.6) |
| `qm.S-nash - R-matched.heldout_other` | 0.2 (-1.8 to 2.2) |
| `qm.S-nash - R-matched.higher/same/lower` | 183/16/1 |
| `qm.S-nash - R.all` | 27.4 (25.3 to 29.5) |
| `qm.S-nash - R.heldout` | -4.4 (-8.5 to -0.4) |
| `qm.S-nash - R.safety` | 20.9 (17.3 to 24.5) |
| `qm.S-nash - R.efficiency` | 11.8 (6.9 to 16.6) |
| `qm.S-nash - R.equity` | 60.4 (55.2 to 65.6) |
| `qm.S-nash - R.mindomain` | 35.7 (32.5 to 38.8) |
| `qm.S-nash - R.medrec` | -5.0 (-11.2 to 1.2) |
| `qm.S-nash - R.heldout_other` | 0.4 (-1.5 to 2.4) |
| `qm.S-nash - R.higher/same/lower` | 181/19/0 |
| `qm.S-nash - single.all` | 44.6 (42.9 to 46.2) |
| `qm.S-nash - single.heldout` | -1.0 (-4.2 to 2.1) |
| `qm.S-nash - single.safety` | 42.4 (39.8 to 45.0) |
| `qm.S-nash - single.efficiency` | 11.2 (6.8 to 15.7) |
| `qm.S-nash - single.equity` | 80.0 (75.8 to 84.1) |
| `qm.S-nash - single.mindomain` | 45.9 (43.2 to 48.5) |
| `qm.S-nash - single.medrec` | -3.0 (-8.6 to 2.6) |
| `qm.S-nash - single.heldout_other` | 1.3 (-0.2 to 2.9) |
| `qm.S-nash - single.higher/same/lower` | 200/0/0 |
| `qm.S-nash - v1-B.all` | 40.7 (38.2 to 43.2) |
| `qm.S-nash - v1-B.heldout` | -10.3 (-15.0 to -5.5) |
| `qm.S-nash - v1-B.safety` | 34.5 (31.5 to 37.5) |
| `qm.S-nash - v1-B.efficiency` | 35.4 (29.4 to 41.3) |
| `qm.S-nash - v1-B.equity` | 59.9 (54.5 to 65.3) |
| `qm.S-nash - v1-B.mindomain` | 40.6 (37.6 to 43.5) |
| `qm.S-nash - v1-B.medrec` | -13.0 (-20.2 to -5.8) |
| `qm.S-nash - v1-B.heldout_other` | -0.9 (-3.2 to 1.3) |
| `qm.S-nash - v1-B.higher/same/lower` | 194/5/1 |
| `qm.S-nash - v1-N.all` | 33.8 (31.4 to 36.2) |
| `qm.S-nash - v1-N.heldout` | -25.4 (-30.9 to -19.8) |
| `qm.S-nash - v1-N.safety` | 25.7 (22.5 to 28.9) |
| `qm.S-nash - v1-N.efficiency` | 25.2 (19.8 to 30.7) |
| `qm.S-nash - v1-N.equity` | 55.7 (50.4 to 60.9) |
| `qm.S-nash - v1-N.mindomain` | 35.8 (32.4 to 39.2) |
| `qm.S-nash - v1-N.medrec` | -40.0 (-47.9 to -32.1) |
| `qm.S-nash - v1-N.heldout_other` | -2.0 (-4.1 to 0.2) |
| `qm.S-nash - v1-N.higher/same/lower` | 189/9/2 |
| `qm.S-nash - S-sum.all` | -0.1 (-0.5 to 0.4) |
| `qm.S-nash - S-sum.heldout` | -0.4 (-1.0 to 0.2) |
| `qm.S-nash - S-sum.safety` | 0.2 (-0.6 to 1.1) |
| `qm.S-nash - S-sum.efficiency` | -0.9 (-2.3 to 0.5) |
| `qm.S-nash - S-sum.equity` | -0.2 (-0.8 to 0.4) |
| `qm.S-nash - S-sum.mindomain` | 0.5 (-0.4 to 1.4) |
| `qm.S-nash - S-sum.medrec` | 0.5 (-0.5 to 1.5) |
| `qm.S-nash - S-sum.heldout_other` | -1.1 (-2.6 to 0.4) |
| `qm.S-nash - S-sum.higher/same/lower` | 10/177/13 |
| `qm.S-nash - S-maxmin.all` | -0.0 (-0.4 to 0.4) |
| `qm.S-nash - S-maxmin.heldout` | -0.2 (-0.8 to 0.3) |
| `qm.S-nash - S-maxmin.safety` | -0.4 (-1.2 to 0.5) |
| `qm.S-nash - S-maxmin.efficiency` | 1.4 (-0.2 to 3.0) |
| `qm.S-nash - S-maxmin.equity` | -0.1 (-0.8 to 0.6) |
| `qm.S-nash - S-maxmin.mindomain` | -0.8 (-1.7 to 0.1) |
| `qm.S-nash - S-maxmin.medrec` | 0.5 (-0.5 to 1.5) |
| `qm.S-nash - S-maxmin.heldout_other` | -0.8 (-2.2 to 0.5) |
| `qm.S-nash - S-maxmin.higher/same/lower` | 15/172/13 |
| `qm.R-matched - R.all` | -0.3 (-2.9 to 2.4) |
| `qm.R-matched - R.heldout` | -3.0 (-7.0 to 1.0) |
| `qm.R-matched - R.safety` | -1.8 (-5.9 to 2.3) |
| `qm.R-matched - R.efficiency` | -0.3 (-5.7 to 5.1) |
| `qm.R-matched - R.equity` | 0.8 (-4.0 to 5.6) |
| `qm.R-matched - R.mindomain` | 1.0 (-2.0 to 4.1) |
| `qm.R-matched - R.medrec` | -4.0 (-9.9 to 1.9) |
| `qm.R-matched - R.heldout_other` | 0.2 (-1.7 to 2.2) |
| `qm.R-matched - R.higher/same/lower` | 80/51/69 |
| `qm.R - single.all` | 17.2 (15.0 to 19.3) |
| `qm.R - single.heldout` | 3.4 (-0.7 to 7.5) |
| `qm.R - single.safety` | 21.5 (17.9 to 25.2) |
| `qm.R - single.efficiency` | -0.5 (-4.9 to 3.9) |
| `qm.R - single.equity` | 19.6 (15.6 to 23.6) |
| `qm.R - single.mindomain` | 10.2 (7.8 to 12.6) |
| `qm.R - single.medrec` | 2.0 (-4.1 to 8.1) |
| `qm.R - single.heldout_other` | 0.9 (-0.6 to 2.4) |
| `qm.R - single.higher/same/lower` | 154/37/9 |
| `qm.v1-N - v1-B.all` | 7.0 (3.8 to 10.1) |
| `qm.v1-N - v1-B.heldout` | 15.1 (9.1 to 21.0) |
| `qm.v1-N - v1-B.safety` | 8.8 (5.3 to 12.2) |
| `qm.v1-N - v1-B.efficiency` | 10.1 (2.8 to 17.5) |
| `qm.v1-N - v1-B.equity` | 4.2 (-2.7 to 11.2) |
| `qm.v1-N - v1-B.mindomain` | 4.8 (1.8 to 7.7) |
| `qm.v1-N - v1-B.medrec` | 27.0 (17.8 to 36.2) |
| `qm.v1-N - v1-B.heldout_other` | 1.0 (-1.6 to 3.7) |
| `qm.v1-N - v1-B.higher/same/lower` | 103/44/53 |
| `qm.v1-A - v1-N.all` | 1.1 (-1.7 to 3.9) |
| `qm.v1-A - v1-N.heldout` | 1.3 (-3.8 to 6.4) |
| `qm.v1-A - v1-N.safety` | -0.8 (-4.1 to 2.5) |
| `qm.v1-A - v1-N.efficiency` | 3.8 (-2.2 to 9.7) |
| `qm.v1-A - v1-N.equity` | 2.1 (-4.5 to 8.8) |
| `qm.v1-A - v1-N.mindomain` | 1.1 (-2.3 to 4.5) |
| `qm.v1-A - v1-N.medrec` | -1.5 (-10.1 to 7.1) |
| `qm.v1-A - v1-N.heldout_other` | -0.1 (-2.0 to 1.8) |
| `qm.v1-A - v1-N.higher/same/lower` | 66/59/75 |
| `qm.S-nash.equity_u4` | 92.0 (88.2 to 95.8) |
| `qm.R-matched.equity_u4` | 9.5 (5.4 to 13.6) |
| `qm.S-nash - R-matched.equity_u4` | 82.5 (76.8 to 88.2) |
| `qm.S-nash.equity_ma3` | 93.8 (88.8 to 98.7) |
| `qm.R-matched.equity_ma3` | 56.2 (46.1 to 66.4) |
| `qm.S-nash - R-matched.equity_ma3` | 37.5 (26.8 to 48.2) |
| `qm.S-nash.equity_non_u4` | 79.9 (75.6 to 84.2) |
| `qm.R-matched.equity_non_u4` | 52.1 (45.4 to 58.9) |
| `qm.S-nash - R-matched.equity_non_u4` | 27.7 (20.8 to 34.7) |
| `qm.S-nash.equity_need_specific` | 53.0 (48.6 to 57.3) |
| `qm.R-matched.equity_need_specific` | 41.8 (37.2 to 46.3) |
| `qm.S-nash - R-matched.equity_need_specific` | 11.2 (6.7 to 15.7) |
| `qm.S-nash.equity_need_specific_visible` | 82.9 (76.7 to 89.1) |
| `qm.R-matched.equity_need_specific_visible` | 65.9 (59.0 to 72.8) |
| `qm.S-nash - R-matched.equity_need_specific_visible` | 17.0 (9.5 to 24.4) |
| `qm.S-nash.equity_need_specific_heldout` | 1.2 (-0.6 to 3.0) |
| `qm.R-matched.equity_need_specific_heldout` | 0.6 (-0.6 to 1.7) |
| `qm.S-nash - R-matched.equity_need_specific_heldout` | 0.6 (-1.5 to 2.7) |
| `cohort_split.analytic_n` | 5148 |
| `cohort_split.holdout_n` | 50 |
| `cohort_split.eligible_n` | 5098 |
| `cohort_split.eval_n` | 200 |
| `cohort_split.remaining_unselected_n` | 4898 |
| `cohort_split.extra_dev_n` | 100 |
| `cohort_split.dev_total_n` | 150 |
| `cohort_split.unused_n` | 4798 |
| `cohort_split.overlap_dev_eval` | 0 |
| `race.n_patients` | 165 |
| `race.S-nash.abs_change` | 5.7 (4.4 to 6.9) |
| `race.S-nash.signed_change` | 0.4 (-1.1 to 2.0) |
| `race.S-nash.flip_pct` | 11.1 |
| `race.S-sum.abs_change` | 6.1 (4.8 to 7.4) |
| `race.S-sum.signed_change` | 0.6 (-1.0 to 2.2) |
| `race.S-sum.flip_pct` | 11.4 |
| `race.S-maxmin.abs_change` | 5.9 (4.6 to 7.2) |
| `race.S-maxmin.signed_change` | 0.3 (-1.3 to 1.8) |
| `race.S-maxmin.flip_pct` | 12.2 |
| `race.R.abs_change` | 14.9 (13.0 to 16.7) |
| `race.R.signed_change` | -1.5 (-4.4 to 1.5) |
| `race.R.flip_pct` | 26.2 |
| `race.single.abs_change` | 7.3 (5.9 to 8.6) |
| `race.single.signed_change` | 0.6 (-1.1 to 2.4) |
| `race.single.flip_pct` | 12.9 |
| `race.S-nash - R.abs_change` | -9.2 (-11.3 to -7.1) |
| `race.S-nash - single.abs_change` | -1.6 (-3.4 to 0.2) |
| `kappa.gptoss20b vs qwen36_35b` | 0.87 (0.86 to 0.89) |
| `kappa.gptoss20b vs medgemma27b` | 0.84 (0.82 to 0.85) |
| `kappa.qwen36_35b vs medgemma27b` | 0.86 (0.85 to 0.87) |
| `kappa.fleiss` | 0.86 (0.85 to 0.87) |
| `n_panel_decisions_all9` | 16362 |
| `kappa.all9.gptoss20b vs qwen36_35b` | 0.81 (0.80 to 0.82) |
| `kappa.all9.gptoss20b vs medgemma27b` | 0.77 (0.76 to 0.78) |
| `kappa.all9.qwen36_35b vs medgemma27b` | 0.81 (0.80 to 0.82) |
| `kappa.all9.fleiss` | 0.80 (0.79 to 0.81) |
| `compute.selection_calls_median` | 36 |
| `compute.selection_tokens_median` | 9956 |
| `compute.R_calls_median` | 15 |
| `compute.R_tokens_median` | 5516 |
| `compute.selection_shared_calls_median_iqr` | 36 (27 to 43) |
| `compute.R_calls_median_iqr` | 15 (9 to 19) |
| `panel.S-nash - R-matched.all.median_p05_p95` | 25.0; 0.0; 50.0 |
| `compute.R-matched_calls_median` | 36 |
| `compute.R-matched_rounds_median` | 5 |
| `selection.nash_vs_sum_sets_differ` | 73 of 200 |
| `selection.nash_vs_maxmin_sets_differ` | 65 of 200 |
| `selection.budget_binding_patients` | 42 |
| `selection.binding_rules_equal_coverage` | 21 of 42 |
| `checklist.items_per_patient_median` | 8 |
| `checklist.visible_items_per_patient_median` | 6 |
| `checklist.items_median_iqr_range` | 8 (IQR 4 to 11; range 4 to 30) |
| `checklist.visible_median_iqr_range` | 6 (IQR 3 to 8; range 3 to 22) |
| `checklist.pool_median_iqr_range` | 25 (IQR 25 to 26; range 23 to 38) |
| `selection.patients_with_gap_fill` | 199 of 200 |
| `selection.patients_with_excluded_action` | 32 of 200 |
| `selection.pool_covers_all_visible` | 186 of 200 |
| `selection.nash_checker_full_coverage` | 161 of 200 |
| `subgroup.race3.Black.all` | n=99; 22.9 (19.8 to 26.0) |
| `subgroup.race3.Black.equity` | 53.3 (45.4 to 61.3) |
| `subgroup.race3.Other.all` | n=35; 29.3 (23.1 to 35.6) |
| `subgroup.race3.Other.equity` | 59.6 (47.5 to 71.6) |
| `subgroup.race3.White.all` | n=66; 24.5 (21.2 to 27.9) |
| `subgroup.race3.White.equity` | 64.0 (55.0 to 73.0) |
| `subgroup.race3.interaction_p_all` | 0.105 |
| `subgroup.race3.interaction_p_equity` | 0.21 |
| `subgroup.state.VA.all` | n=143; 25.2 (22.6 to 27.8) |
| `subgroup.state.VA.equity` | 60.2 (54.2 to 66.2) |
| `subgroup.state.WA.all` | n=57; 22.9 (18.9 to 27.0) |
| `subgroup.state.WA.equity` | 52.3 (41.2 to 63.5) |
| `subgroup.state.interaction_p_all` | 0.352 |
| `subgroup.state.interaction_p_equity` | 0.19 |
| `subgroup.any_social_need.No.all` | n=140; 25.4 (22.6 to 28.1) |
| `subgroup.any_social_need.No.equity` | 72.9 (67.2 to 78.6) |
| `subgroup.any_social_need.Yes.all` | n=60; 22.6 (19.3 to 26.0) |
| `subgroup.any_social_need.Yes.equity` | 23.2 (17.9 to 28.4) |
| `subgroup.any_social_need.interaction_p_all` | 0.253 |
| `subgroup.any_social_need.interaction_p_equity` | 8.7e-21 |
| `subgroup.social_count3.0.all` | n=140; 25.4 (22.6 to 28.1) |
| `subgroup.social_count3.0.equity` | 72.9 (67.2 to 78.6) |
| `subgroup.social_count3.1.all` | n=27; 28.3 (24.7 to 31.8) |
| `subgroup.social_count3.1.equity` | 33.3 (26.7 to 40.0) |
| `subgroup.social_count3.>=2.all` | n=33; 18.0 (13.1 to 22.9) |
| `subgroup.social_count3.>=2.equity` | 14.8 (8.0 to 21.7) |
| `subgroup.social_count3.interaction_p_all` | 0.019 |
| `subgroup.social_count3.interaction_p_equity` | 7.6e-21 |
| `complete_visible.S-nash` | 149 of 200 (74.5%) |
| `complete_visible.S-sum` | 145 of 200 (72.5%) |
| `complete_visible.S-maxmin` | 146 of 200 (73.0%) |
| `complete_visible.R-matched` | 4 of 200 (2.0%) |
| `complete_visible.R` | 4 of 200 (2.0%) |
| `complete_visible.single` | 0 of 200 (0.0%) |
| `complete_visible.v1-N` | 1 of 200 (0.5%) |
| `complete_visible.v1-A` | 0 of 200 (0.0%) |
| `complete_visible.v1-B` | 0 of 200 (0.0%) |
| `complete_visible.discordant S-nash only/R-matched only` | 145/0 |
| `v1judge.deepseek.N-B.composite` | 0.008 (0.001 to 0.014) |
| `v1judge.deepseek.N-A.composite` | -0.002 (-0.009 to 0.004) |
| `v1judge.deepseek.N-B.improved/tied/worse` | 35/142/23 |
| `v1judge.deepseek-r1:8b.N-B.safety` | 0.026 (0.018 to 0.035) |
| `v1judge.deepseek-r1:8b.N-B.efficiency` | 0.008 (0.003 to 0.013) |
| `v1judge.deepseek-r1:8b.N-B.equity` | -0.011 (-0.030 to 0.007) |
| `v1judge.deepseek-r1:8b.N-B.composite` | 0.008 (0.001 to 0.014) |
| `v1judge.gpt-oss:20b.N-B.safety` | 0.061 (0.049 to 0.073) |
| `v1judge.gpt-oss:20b.N-B.efficiency` | 0.030 (0.019 to 0.040) |
| `v1judge.gpt-oss:20b.N-B.equity` | 0.014 (0.000 to 0.028) |
| `v1judge.gpt-oss:20b.N-B.composite` | 0.035 (0.025 to 0.045) |
| `v1judge.llama3.1:8b.N-B.safety` | 0.025 (0.016 to 0.034) |
| `v1judge.llama3.1:8b.N-B.efficiency` | -0.010 (-0.016 to -0.003) |
| `v1judge.llama3.1:8b.N-B.equity` | 0.019 (0.012 to 0.027) |
| `v1judge.llama3.1:8b.N-B.composite` | 0.012 (0.007 to 0.016) |
| `v1judge.icc2_1_all_three.safety` | 0.18 |
| `v1judge.icc2_1_all_three.efficiency` | 0.00 |
| `v1judge.icc2_1_all_three.equity` | 0.05 |
| `v1judge.icc2_1_all_three.composite` | 0.03 |
| `v1judge.sign_agreement.deepseek-r1:8b vs gpt-oss:20b` | 26.5 |
| `v1judge.sign_agreement.deepseek-r1:8b vs llama3.1:8b` | 36.5 |
| `v1judge.sign_agreement.gpt-oss:20b vs llama3.1:8b` | 47.5 |
| `overall.deepseek-r1:8b.S-nash` | 0.775 (0.768 to 0.781) |
| `overall.deepseek-r1:8b.S-nash.pct_0.75` | 49.5 |
| `overall.deepseek-r1:8b.S-sum` | 0.773 (0.766 to 0.779) |
| `overall.deepseek-r1:8b.S-sum.pct_0.75` | 51.0 |
| `overall.deepseek-r1:8b.S-maxmin` | 0.773 (0.767 to 0.779) |
| `overall.deepseek-r1:8b.S-maxmin.pct_0.75` | 51.0 |
| `overall.deepseek-r1:8b.R-matched` | 0.758 (0.753 to 0.763) |
| `overall.deepseek-r1:8b.R-matched.pct_0.75` | 60.5 |
| `overall.deepseek-r1:8b.R` | 0.755 (0.750 to 0.760) |
| `overall.deepseek-r1:8b.R.pct_0.75` | 65.5 |
| `overall.deepseek-r1:8b.single` | 0.756 (0.749 to 0.764) |
| `overall.deepseek-r1:8b.single.pct_0.75` | 34.5 |
| `overall.deepseek-r1:8b.S-nash - R-matched` | 0.017 (0.009 to 0.024) |
| `overall.deepseek-r1:8b.S-nash - R-matched.higher/same/lower` | 76/90/34 |
| `overall.deepseek-r1:8b.S-nash - R` | 0.020 (0.012 to 0.028) |
| `overall.deepseek-r1:8b.S-nash - R.higher/same/lower` | 80/90/30 |
| `overall.deepseek-r1:8b.S-nash - single` | 0.019 (0.009 to 0.029) |
| `overall.deepseek-r1:8b.S-nash - single.higher/same/lower` | 111/38/51 |
| `overall.deepseek-r1:8b.R - single` | -0.001 (-0.010 to 0.007) |
| `overall.deepseek-r1:8b.R - single.higher/same/lower` | 85/51/64 |
| `overall.deepseek-r1:8b.spearman_with_coverage` | 0.11 |
| `overall.llama3.1:8b.S-nash` | 0.830 (0.824 to 0.835) |
| `overall.llama3.1:8b.S-nash.pct_0.75` | 0.0 |
| `overall.llama3.1:8b.S-sum` | 0.829 (0.823 to 0.834) |
| `overall.llama3.1:8b.S-sum.pct_0.75` | 0.0 |
| `overall.llama3.1:8b.S-maxmin` | 0.828 (0.823 to 0.834) |
| `overall.llama3.1:8b.S-maxmin.pct_0.75` | 0.0 |
| `overall.llama3.1:8b.R-matched` | 0.820 (0.813 to 0.827) |
| `overall.llama3.1:8b.R-matched.pct_0.75` | 0.0 |
| `overall.llama3.1:8b.R` | 0.819 (0.812 to 0.825) |
| `overall.llama3.1:8b.R.pct_0.75` | 0.0 |
| `overall.llama3.1:8b.single` | 0.841 (0.834 to 0.849) |
| `overall.llama3.1:8b.single.pct_0.75` | 0.0 |
| `overall.llama3.1:8b.S-nash - R-matched` | 0.010 (0.001 to 0.018) |
| `overall.llama3.1:8b.S-nash - R-matched.higher/same/lower` | 78/66/56 |
| `overall.llama3.1:8b.S-nash - R` | 0.011 (0.003 to 0.018) |
| `overall.llama3.1:8b.S-nash - R.higher/same/lower` | 81/56/63 |
| `overall.llama3.1:8b.S-nash - single` | -0.012 (-0.021 to -0.003) |
| `overall.llama3.1:8b.S-nash - single.higher/same/lower` | 56/65/79 |
| `overall.llama3.1:8b.R - single` | -0.023 (-0.032 to -0.013) |
| `overall.llama3.1:8b.R - single.higher/same/lower` | 49/54/97 |
| `overall.llama3.1:8b.spearman_with_coverage` | -0.11 |
| `overall.spearman_between_judges` | 0.11 |
| `overall.sign_agreement_primary_pct` | 46.5 |
| `phys.kappa.basu_vs_panel` | 0.75 (0.64 to 0.85) |
| `phys.kappa.morgan_vs_panel` | 0.50 (0.38 to 0.63) |
| `phys.kappa.moher_vs_panel` | 0.52 (0.38 to 0.65) |
| `phys.fleiss.all_three` | 0.48 (0.37 to 0.58) |
| `phys.kappa.nonauthor_pair` | 0.42 (0.27 to 0.57) |
| `phys.kappa.majority_vs_panel` | 0.66 (0.54 to 0.77) |
| `phys.kappa.nonauthor_pooled_vs_panel` | 0.51 (0.42 to 0.60) |
| `phys.agree_pct.basu_vs_panel` | 87.3 |
| `phys.agree_pct.morgan_vs_panel` | 74.7 |
| `phys.agree_pct.moher_vs_panel` | 76.0 |
| `phys.yes_pct.S-nash` | 82.2 |
| `phys.panel_yes_pct_sample.S-nash` | 80.0 |
| `phys.yes_pct.basu.S-nash` | 82.2 |
| `phys.yes_pct.morgan.S-nash` | 86.7 |
| `phys.yes_pct.moher.S-nash` | 77.8 |
| `phys.yes_pct.R-matched` | 55.6 |
| `phys.panel_yes_pct_sample.R-matched` | 44.4 |
| `phys.yes_pct.basu.R-matched` | 48.9 |
| `phys.yes_pct.morgan.R-matched` | 71.1 |
| `phys.yes_pct.moher.R-matched` | 46.7 |
| `phys.yes_pct.v1-B` | 51.1 |
| `phys.panel_yes_pct_sample.v1-B` | 33.3 |
| `phys.yes_pct.basu.v1-B` | 50.0 |
| `phys.yes_pct.morgan.v1-B` | 56.7 |
| `phys.yes_pct.moher.v1-B` | 46.7 |
| `phys.yes_pct.single` | 35.6 |
| `phys.panel_yes_pct_sample.single` | 16.7 |
| `phys.yes_pct.basu.single` | 20.0 |
| `phys.yes_pct.morgan.single` | 50.0 |
| `phys.yes_pct.moher.single` | 36.7 |
| `phys.prefer_selection.basu` | 17 of 20 (85.0; 64.0 to 94.8) |
| `phys.prefer_selection.morgan` | 4 of 20 (20.0; 8.1 to 41.6) |
| `phys.prefer_selection.moher` | 0 of 20 (0.0; 0.0 to 16.1) |
| `phys.prefer_selection.majority` | 3 of 20 (15.0; 5.2 to 36.0) |
| `phys.prefer_selection.majority_without_author` | 0 of 16 (0.0; 0.0 to 19.4) |
| `phys.flagged.basu.S-nash` | 6 of 20 |
| `phys.flagged.morgan.S-nash` | 1 of 20 |
| `phys.flagged.moher.S-nash` | 6 of 20 |
| `phys.flagged.any_physician.S-nash` | 9 of 20 |
| `phys.flagged.basu.R-matched` | 18 of 20 |
| `phys.flagged.morgan.R-matched` | 2 of 20 |
| `phys.flagged.moher.R-matched` | 12 of 20 |
| `phys.flagged.any_physician.R-matched` | 20 of 20 |
| `words.S-nash` | 205 |
| `words.S-sum` | 207 |
| `words.S-maxmin` | 209 |
| `words.R-matched` | 216 |
| `words.R` | 210 |
| `words.single` | 168 |
| `words.v1-N` | 389 |
| `words.v1-A` | 387 |
| `words.v1-B` | 393 |

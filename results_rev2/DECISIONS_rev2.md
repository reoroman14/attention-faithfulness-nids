# DECISIONS_rev2: fixed design for the Scientific Reports major revision (Reviewer 1)

Recorded 2026-11-30 23:34 Amman time (UTC+3), from Windows Get-Date (time zone Jordan Standard Time), in Task 55.
Source of the design: handoff\51_review2_plan.md (Task 54). The author approved its recommendations; they are fixed
as written below. This file is frozen: nothing may change it later. Its md5 is recorded in handoff\52_rev2_prep.md
and in results_rev2\DECISIONS_rev2.md.md5.

No new model had been trained and no new attack row existed when this file was written.

## The eight decisions

1. New training seeds 3, 4, 5, 6, 7, 8, 9 (10 in total with 0, 1, 2), run in this fixed order. Calendar cut-off: a
   seed whose A8x run has not finished by 8 Dec 2026 18:00 (Amman) is reported as not completed for time; only the
   last seeds can be dropped, never a chosen one.
2. Scope per new seed: D, D+, A1 eps 1, A6, A8 (2017 and 2018), A8x (3 settings), A6x (3 settings), Stage 9 scoring.
   Adaptive controls c0 to a2 and the clean explanations (RQ1) stay at 3 seeds.
3. Source rows under new seeds: keep the existing fixed source set; for seed s drop the rows that seed s misclassifies
   (primary); sensitivity = rows correct under all 10 seeds, for all seeds.
4. Primary interval across initialisations: two-way crossed bootstrap (resample seeds and source rows with
   replacement, the same row draw for every drawn seed within a replicate, 10,000 replicates, percentile 95%), plus
   the seed-level t interval (S-1 df), plus counts of seeds above, below and equal to 0. Conditional row-level
   interval labelled separately. No P values.
5. Second random draw of source rows: ranks 150 to 299 of the saved random order, both datasets, seeds 0 to 2
   (detectors and thresholds unchanged).
6. Control b adaptive subset: first 50 rows per class of the saved random order, 3 seeds, 3 settings, both datasets,
   attacker as in Stage B (stand-in, A6 selection), chunk 25 with the existing shared-memory gate; fallback chunk 10,
   then the exact chunked gradient.
7. Extra FPR targets: 1% and 10% (the main target stays 5%), thresholds from the held-out validation negatives;
   report D and D+.
8. Abstract: delete the A6x sentence if needed for room; A6 wording option A.

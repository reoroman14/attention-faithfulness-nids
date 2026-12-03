# Analysis choices for the final revision-2 analysis (Task 58), fixed BEFORE any result was computed

Recorded 2026-12-03 02:14 Amman time (UTC+3), from Windows Get-Date, in Task 58. Read-only after writing; its md5 is
in handoff\55_analysis.md.

## State when this file was written

- DECISIONS_rev2.md md5 9cae6f49972a81a7c9acc9bb0ca95ebb, AMENDMENT_1_rev2.md md5 7825190685c1b896a24f33454ce57a2e,
  AMENDMENT_2_rev2.md md5 776fba5027a7b79043aa6dcf3a0ed22f (all verified, unchanged).
- All GPU steps had finished (steps\*.done for seed3 to seed9, draw2, bsubset_chunk25).
- In Task 58, only file names, column names, row shapes and file presence had been inspected. No union, no Delta, no
  detection or success rate, no FPR and no per-seed value of any new seed, of draw 2 or of the b subset had been
  computed or read. (The runner's own stage9b `summary` phase wrote results_rev2\stage9\adaptive_bsubset\summary_union.csv
  and summary_tpr.csv on 3 Dec 01:47 as a pre-registered step; their values were not read before this file.)

## Rules taken from the decisions file (no choice)

- Seeds 0 to 9 (decision 1; all completed before the cut-off). V1 rows (common classes, near-duplicate rows removed).
- Delta_s = share of V1 source rows of seed s that are successful and undetected for D+ facing A1 + A8x x 3 minus the
  same share for D facing A1 + A6 x 3 (union: a row counts if any of the attacks flips it to benign and the detector
  score is below its saved threshold), per seed s.
- Primary row set (decision 3): the fixed source set; for seed s, the rows that seed s misclassifies are dropped.
  Sensitivity: the rows correct under all 10 seeds, for all seeds.
- Intervals (decision 4): two-way crossed bootstrap (seeds and source rows with replacement, the same row draw for every
  drawn seed in a replicate, 10,000 replicates, percentile 95%); seed-level t interval (S - 1 = 9 df); counts of seeds
  above, below and equal to 0; conditional row-level interval labelled separately. No P values.
- Second draw (decision 5, Amendment 1): ranks 150 to 299, both datasets, seeds 0 to 2, detectors and thresholds
  unchanged; 2018 DoS Slowloris per Amendment 1.
- Control b subset (decision 6, Amendment 2): first 50 rows per class, seeds 0 to 2, 3 settings, both datasets, chunk 25.
- FPR targets (decision 7): 1% and 10% besides 5%, thresholds from the held-out validation negatives, D and D+.

## Choices where the decisions file is silent (chosen before looking at the results; applied everywhere)

1. **Which rows a seed misclassifies.** Seeds 3 to 9: `clean_correct == False` in their a1only_constrained_A1_eps1.parquet
   (results_rev2\stage5\seed{s} for 2017, results_rev2\stage7\stage7d\seed{s} for 2018). Seeds 0 to 2: no row is
   dropped, because every source row was selected among rows correct under seeds 0, 1 and 2. The 10-seed intersection
   is the set of rows with clean_correct True for all of seeds 3 to 9.
2. **Point estimate across seeds** = the mean of the per-seed Delta_s (unweighted over seeds; plan 51 section 1.d). The
   row-weighted pooled share (all retained (seed, row) cells together) is reported beside it as a secondary number.
3. **Bootstrap statistic** = the same statistic as the point estimate. In each replicate: draw S seeds and R row indices
   with replacement (R = number of V1 rows of the fixed source set); for each drawn seed, Delta* = the mean over the
   drawn rows that this seed retains (with multiplicity); the replicate value is the mean of Delta* over the drawn seeds
   (with multiplicity). Conditional row-cluster interval: the same with the seeds fixed (each seed once), rows drawn
   jointly for all seeds. 10,000 replicates each, percentile 2.5 and 97.5.
4. **RNG seeds**: numpy default_rng(zlib.crc32(key)) with key "rev2final|<analysis>|<year>|<rowset>|<method>". The
   keys are written into every output table.
5. **Variance components**: two-way random-effects ANOVA without replication (method of moments, negative components
   set to 0), on the seed x row matrix of paired differences, over the rows retained by every seed (= the 10-seed
   intersection, the complete columns of the primary matrix), as in the method-check file.
6. **Regression check before anything else**: seeds 0 to 2, all V1 rows (the original rule: rows correct under seeds 0
   to 2 = all source rows): per-seed Delta and the row-weighted pooled Delta, and the pooled interval recomputed with the
   original stage9b boot_diff (1,000 replicates, rng crc32("<year>|V1|headline: D A1+A6x3, D+ A1+A8x x3|pooled")).
   Must equal results\stage9\a8x\summary_union.csv (and therefore the published 2017 +0.114 / -0.037 / +0.149, pooled
   +0.075 [+0.061, +0.090]; 2018 -0.050 / +0.040 / +0.039, pooled +0.009 [+0.001, +0.018]). The script stops if not.
7. **Secondary rows of part A, same machinery, labelled secondary**: V0; the A6x row for D (D: A1 + A6x x 3); the
   stand-in row (D+: A1 + A8 x 3). 2017 V1 primary stays the deciding quantity, then 2018 V1 primary.
8. **Second draw (part B)**: Delta with D = A1 + A6 x 3 and D+ = A1 + A8x x 3 from the draw-2 rows, V1, seeds 0 to 2.
   Same estimate and intervals as part A, with S = 3 (t with 2 df; crossed bootstrap labelled "3 seeds: only 10
   distinct seed multisets"). Next to it: draw 1 (ranks 0 to 149) for seeds 0 to 2, all classes and restricted to the
   classes present in draw 2 (like for like: 2017 without Bot, 2018 without Web attack). Per class: shares of D and D+
   and Delta, cell-pooled over seeds 0 to 2, for both draws. Agreement: per-seed difference draw 2 minus draw 1 (like for
   like), its mean, and a conditional bootstrap interval of the mean difference (seeds fixed; rows of each draw resampled
   independently, 10,000 replicates). **No pooled 300-row analysis**: decision 5 defines draw 2 as a separate draw
   and does not provide for pooling, so none is computed.
9. **Control b subset (part C)**: subset = the positions present in results_rev2\stage9\adaptive_bsubset\{year}\
   seed{s}\rows_B_b_*.parquet. Reported on V1 rows of the subset (plan 51 section 3.d item 1), V0 beside it.
   - Per year, seed and setting: success = mean(flipped) of B_b_<setting>; successful and undetected by b =
     mean(flipped & score_b < thr_b).
   - Unions on the same subset rows, per seed and cell-pooled over seeds 0 to 2: b adaptive (A1 + B_b x 3); b
     non-adaptive, the original control b number (A1 + A6 x 3 scored by b); D (A1 + A6 x 3); D+ stand-in (A1 + A8 x 3,
     as in Table 5); D+ exact (A1 + A8x x 3); controls c0, c1, c2, a1, a2 adaptive (A1 + B_k x 3, from the saved Stage B
     rows) on the same rows.
   - Full set (all V1 rows, seeds 0 to 2): b non-adaptive, D, D+ (A8), D+ (A8x), controls adaptive.
   - Intervals: per-seed values; seed t (2 df); conditional row-cluster bootstrap over the subset rows (seeds fixed,
     10,000). Differences b adaptive minus D, minus D+ (A8), minus D+ (A8x), and minus b non-adaptive, with the same
     intervals. Labelled "subset, n = <V1 rows> per seed; seeds 0 to 2; conditional"; never pooled with full-set rows.
10. **FPR (part D)**: 5% target as in cpu_analyses_rev2 part (a) for D, D+ and every control present in the score files,
    all negatives and non-flagged negatives (near duplicate of a training row, nn distance < 1e-3): Clopper-Pearson 95%
    per seed and pooled over seeds (exact), plus the seed-level t interval (S - 1 df). Targets 1%, 5%, 10% for D and D+:
    threshold = np.quantile(decision on the 50,000 held-out negatives, 1 - target) with the saved defender (the 5% value
    must equal the saved threshold); realised test FPR with Clopper-Pearson per seed and pooled, seed t interval.
    Delta at each target with D = A1 + A6x x 3 and D+ = A1 + A8x x 3, V1, primary row rule, same intervals as part A,
    label "candidates optimised for the 5% threshold, evaluated at the stated threshold" (plan 51 section 4.b).
11. **Quality checks (part E)**: printed and saved; any failure stops the script before results are written, except
    the counts, which are reported.
12. **Rounding** in the report: 3 decimals for shares and Delta; intervals as computed.

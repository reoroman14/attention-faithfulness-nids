# Extension of the final revision-2 analysis to 10 seeds (Task 59), choices fixed BEFORE any result was computed

Recorded 2026-12-03 03:40 Amman time (UTC+3), in Task 59. Read-only after writing; its md5 is in
handoff\56_paper_rev2.md.

## Why

handoff\55_analysis.md section 10, items 8, 9 and 15, lists three manuscript statements that rested on seeds 0 to 2:
the direction per attack setting and on the other row sets (item 8), the unequal-effort sensitivity (item 9) and the
paired TPR differences of A8x (item 15). Task 59 decided, before computing anything, to recompute them across the 10
seeds with the machinery of src_rev2\cpu_final_rev2.py (decision recorded in handoff\56_paper_rev2.md).

## State when this file was written

- DECISIONS_rev2.md md5 9cae6f49972a81a7c9acc9bb0ca95ebb, AMENDMENT_1_rev2.md 7825190685c1b896a24f33454ce57a2e,
  AMENDMENT_2_rev2.md 776fba5027a7b79043aa6dcf3a0ed22f, 00_ANALYSIS_CHOICES_before_results.md
  8a17348a526663526d395f1fe311ae67 (verified, unchanged).
- None of the quantities below had been computed for seeds 3 to 9. Their seeds 0 to 2 values are published (rev1).

## Choices (all as in 00_ANALYSIS_CHOICES_before_results.md unless stated)

1. Seeds 0 to 9; primary row rule of decision 3 (seeds 3 to 9 drop the rows with a1only clean_correct False; seeds 0
   to 2 drop none). No intersection rows (part A showed the two rules agree; the extension reports the primary rule).
2. Unions (successful and undetected = flipped and score below the saved threshold of the detector; any attack of the
   union):
   - per setting t in lam1, lam100, norm_w0.5: D faces A1 + A6_t, D+ faces A1 + A8x_t; row set V1;
   - headline (D: A1 + A6 x 3; D+: A1 + A8x x 3) and stand-in (D: A1 + A6 x 3; D+: A1 + A8 x 3) on V2 (and the stand-in
     on V0; the headline on V0 is in A_headline.csv already);
   - unequal effort: D: A1 + A6 x 3; D+: A1 + A8 x 3 + A8x x 3; row set V1.
   Row sets: V0 and V1 as in cpu_analyses_rev2.keep_pos; V2 as in src_rev2\stage9_dplus_ablation.keep_pos (common
   classes without DoS Slowloris and web attack, as in the published V2).
3. Paired TPR difference (item 15): per seed s, attack a in A8x_lam1, A8x_lam100, A8x_norm_w0.5, A8_lam1, A8_lam100,
   A8norm_w0.5 and row set in V0, V1, V2: over the retained source rows that attack a flipped, mean of
   [score_Dplus >= thr_Dplus] minus [score_D >= thr_D] (as stage6d paired_boot). Cell matrix M[s, row] = that
   difference for flipped rows, missing otherwise; same summarise() as part A (the seed mean of the per-seed values).
4. Statistics: mean of the per-seed values; two-way crossed bootstrap (10,000 replicates, percentile 95%, the same row
   draw for every drawn seed); seed t interval (9 df); counts above, below and equal to 0; conditional row-cluster
   interval (seeds fixed). RNG numpy default_rng(zlib.crc32(key)), key "rev2ext|<part>|<year>|<rowset>|<name>". No P
   values.
5. Regression check first: on seeds 0 to 2 with the original rule, the per-seed values of the per-setting unions, the
   V2 headline, the stand-in V0 and V2 rows and the unequal-effort union must equal results\stage9\a8x\summary_union.csv
   (per-seed rows, 1e-12), and the per-seed-pooled TPR differences on seeds 0 to 2 must equal
   results\stage9\a8x\summary_tpr.csv (tpr_diff, pooled over seeds 0 to 2, 1e-12). The script stops on any mismatch.
6. Outputs: new files only, prefixed F_, in results_rev2\cpu\final; the script refuses to overwrite.

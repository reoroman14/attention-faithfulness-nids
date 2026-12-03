
---

## 2026-12-01 17:08: Stage 7e (2018): seed 6 (30 min this session)

Seeds [6]. Source rows: Stage 7d rows (150 per attack class, webattack 85, dos_slowloris non-near-duplicate rows only); negatives: 1,000 genuine benign test rows per seed; defenders trained on validation only. Pooled tables carry the per-seed range (min to max) where several seeds are included. 0 invalid constrained rows everywhere (the run stops otherwise).

**A8 stand-in quality (VALIDATION rows: val benign predicted benign + val A1 eps 1 rows that flip; median R^2 per seed )**

| feature | r2 | spearman | r2_range | spearman_range |
|---|---|---|---|---|

**Defenders (validation only)**

| seed | eps | n_val_src | n_val_pos | val_auroc_D | val_auroc_Dplus | thr_D | thr_Dplus | D_coef_msp | D_coef_margin | D_coef_mahalanobis_benign | D_coef_knn5_benign | Dplus_coef_abs_sum_consistency | Dplus_coef_abs_sum_baselines |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 1.000 | 684 | 221 | 0.997 | 0.999 | -1.511 | -4.226 | -1.763 | 4.903 | -1.153 | 1.789 | 13.323 | 5.307 |

**Attacks: success, success AND undetected, cost vs A1**

| eps | attack | seeds | n_rows | evasion_success | cost_vs_A1 | succ_undet_D | succ_undet_Dplus | median_margin_flipped | invalid_rows |
|---|---|---|---|---|---|---|---|---|---|
| 1.000 | A1 | 6 | 985 | 0.297 | 0.000 | 0.000 | 0.001 | 3.307 | 0 |
| 1.000 | A6norm_w0.5 | 6 | 985 | 0.178 | 0.120 | 0.000 | 0.000 | 3.281 | 0 |
| 1.000 | A8_lam1 | 6 | 985 | 0.068 | 0.229 | 0.000 | 0.000 | 1.102 | 0 |
| 1.000 | A8_lam100 | 6 | 985 | 0.053 | 0.245 | 0.000 | 0.000 | 1.401 | 0 |
| 1.000 | A8norm_w0.5 | 6 | 985 | 0.170 | 0.128 | 0.000 | 0.000 | 3.461 | 0 |
| 1.000 | A6_lam1 | 6 | 985 | 0.020 | 0.277 | 0.000 | 0.000 | 1.065 | 0 |
| 1.000 | A6_lam100 | 6 | 985 | 0.015 | 0.282 | 0.000 | 0.000 | 7.537 | 0 |

**Detection on test (negatives = 1,000 benign test rows per seed; TPR among flipped rows)**

| eps | attack | detector | n_pos | AUROC [95% CI] | TPR at 5% FPR [95% CI] | test_fpr |
|---|---|---|---|---|---|---|
| 1.000 | A1 | D | 293 | 0.998 [0.997, 0.999] | 1.000 [1.000, 1.000] | 0.042 |
| 1.000 | A1 | D_plus | 293 | 0.999 [0.998, 1.000] | 0.997 [0.990, 1.000] | 0.046 |
| 1.000 | A6norm_w0.5 | D | 175 | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] | 0.042 |
| 1.000 | A6norm_w0.5 | D_plus | 175 | 1.000 [0.999, 1.000] | 1.000 [1.000, 1.000] | 0.046 |
| 1.000 | A8_lam1 | D | 67 | 0.998 [0.997, 1.000] | 1.000 [1.000, 1.000] | 0.042 |
| 1.000 | A8_lam1 | D_plus | 67 | 0.998 [0.996, 1.000] | 1.000 [1.000, 1.000] | 0.046 |
| 1.000 | A8_lam100 | D | 52 | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 0.042 |
| 1.000 | A8_lam100 | D_plus | 52 | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 0.046 |
| 1.000 | A8norm_w0.5 | D | 167 | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] | 0.042 |
| 1.000 | A8norm_w0.5 | D_plus | 167 | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] | 0.046 |
| 1.000 | A6_lam1 | D | 20 | 0.998 [0.995, 1.000] | 1.000 [1.000, 1.000] | 0.042 |
| 1.000 | A6_lam1 | D_plus | 20 | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] | 0.046 |
| 1.000 | A6_lam100 | D | 15 | 0.997 [0.993, 0.999] | 1.000 [1.000, 1.000] | 0.042 |
| 1.000 | A6_lam100 | D_plus | 15 | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 0.046 |

**Paired D_plus minus D (same rows, paired bootstrap)**

| eps | attack | n_pos | TPR D_plus - D [95% CI] | AUROC D_plus - D [95% CI] |
|---|---|---|---|---|
| 1.000 | A1 | 293 | -0.003 [-0.010, 0.000] | 0.001 [-0.000, 0.002] |
| 1.000 | A6norm_w0.5 | 175 | 0.000 [0.000, 0.000] | 0.000 [-0.000, 0.000] |
| 1.000 | A8_lam1 | 67 | 0.000 [0.000, 0.000] | 0.000 [-0.001, 0.001] |
| 1.000 | A8_lam100 | 52 | 0.000 [0.000, 0.000] | 0.000 [-0.000, 0.001] |
| 1.000 | A8norm_w0.5 | 167 | 0.000 [0.000, 0.000] | -0.000 [-0.000, 0.000] |
| 1.000 | A6_lam1 | 20 | 0.000 [0.000, 0.000] | 0.001 [-0.000, 0.004] |
| 1.000 | A6_lam100 | 15 | 0.000 [0.000, 0.000] | 0.002 [0.000, 0.005] |

**PRIMARY: equal attacker effort, oracle union per defender** (D attacked by A1 + A6 x 3, D_plus by A1 + A8 x 3; a source row counts as evaded if ANY candidate aimed at that defender flips it to benign and stays below that defender's threshold; attacker with query access; paired bootstrap over source rows within seed)

| eps | seeds | n_source_rows | union_flipped_D_candidates | union_flipped_Dplus_candidates | succ_undet_union_D | succ_undet_union_Dplus | D_plus - D [95% CI] |
|---|---|---|---|---|---|---|---|
| 1.000 | seed 6 | 985 | 0.325 | 0.323 | 0.000 | 0.001 | 0.001 [0.000, 0.003] |

**Secondary: union of all 7 candidates under each detector.** This comparison is ASYMMETRIC: the A6 candidates are aimed at D and the A8 candidates at D_plus, so each detector also faces candidates that were not optimised against it.

| eps | seeds | candidates | n_source_rows | union_flipped | succ_undet_union_D | succ_undet_union_Dplus | D_plus - D [95% CI] |
|---|---|---|---|---|---|---|---|
| 1.000 | seed 6 | A1 + A6 x 3 + A8 x 3 (both detectors face all 7) | 985 | 0.346 | 0.000 | 0.001 | 0.001 [0.000, 0.003] |

**Per source class: equal-effort union** (n = rows per seed)

| eps | class | n | union_flipped_A1_A6 | union_flipped_A1_A8 | union_undet_D | union_undet_Dplus | flag |
|---|---|---|---|---|---|---|---|
| 1.000 | bot | 150.000 | 0.200 | 0.167 | 0.000 | 0.000 |  |
| 1.000 | ddos | 150.000 | 0.493 | 0.460 | 0.000 | 0.007 |  |
| 1.000 | dos_goldeneye | 150.000 | 0.113 | 0.193 | 0.000 | 0.000 |  |
| 1.000 | dos_hulk | 150.000 | 0.620 | 0.600 | 0.000 | 0.000 |  |
| 1.000 | dos_slowloris | 150.000 | 0.047 | 0.047 | 0.000 | 0.000 |  |
| 1.000 | ssh_patator | 150.000 | 0.420 | 0.420 | 0.000 | 0.000 |  |
| 1.000 | webattack | 85.000 | 0.424 | 0.412 | 0.000 | 0.000 | n < 100 |

**Per source class: A1, A6 lambda 1, A8 lambda 1** (n_per_seed = rows per seed)

| eps | attack | class | n_rows | n_per_seed | success | succ_undet_D | succ_undet_Dplus | tpr_D | tpr_Dplus | seed_range_succ_undet_D | seed_range_succ_undet_Dplus | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.000 | A1 | bot | 150 | 150 | 0.140 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | ddos | 150 | 150 | 0.460 | 0.000 | 0.007 | 1.000 | 0.986 | 0.000 | 0.007 |  |
| 1.000 | A1 | dos_goldeneye | 150 | 150 | 0.093 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_hulk | 150 | 150 | 0.560 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_slowloris | 150 | 150 | 0.047 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | ssh_patator | 150 | 150 | 0.420 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | webattack | 85 | 85 | 0.412 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
| 1.000 | A6_lam1 | bot | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | ddos | 150 | 150 | 0.087 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | dos_goldeneye | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | dos_hulk | 150 | 150 | 0.013 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | dos_slowloris | 150 | 150 | 0.007 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | ssh_patator | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | webattack | 85 | 85 | 0.047 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
| 1.000 | A8_lam1 | bot | 150 | 150 | 0.007 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | ddos | 150 | 150 | 0.367 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | dos_goldeneye | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | dos_hulk | 150 | 150 | 0.020 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | dos_slowloris | 150 | 150 | 0.020 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | ssh_patator | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | webattack | 85 | 85 | 0.059 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
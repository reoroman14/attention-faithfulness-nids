
---

## 2026-12-01 07:26: Stage 7e (2018): seed 4 (30 min this session)

Seeds [4]. Source rows: Stage 7d rows (150 per attack class, webattack 85, dos_slowloris non-near-duplicate rows only); negatives: 1,000 genuine benign test rows per seed; defenders trained on validation only. Pooled tables carry the per-seed range (min to max) where several seeds are included. 0 invalid constrained rows everywhere (the run stops otherwise).

**A8 stand-in quality (VALIDATION rows: val benign predicted benign + val A1 eps 1 rows that flip; median R^2 per seed )**

| feature | r2 | spearman | r2_range | spearman_range |
|---|---|---|---|---|

**Defenders (validation only)**

| seed | eps | n_val_src | n_val_pos | val_auroc_D | val_auroc_Dplus | thr_D | thr_Dplus | D_coef_msp | D_coef_margin | D_coef_mahalanobis_benign | D_coef_knn5_benign | Dplus_coef_abs_sum_consistency | Dplus_coef_abs_sum_baselines |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 1.000 | 684 | 269 | 0.997 | 0.998 | -1.527 | -1.923 | -0.911 | 3.320 | 0.230 | 0.772 | 15.646 | 5.247 |

**Attacks: success, success AND undetected, cost vs A1**

| eps | attack | seeds | n_rows | evasion_success | cost_vs_A1 | succ_undet_D | succ_undet_Dplus | median_margin_flipped | invalid_rows |
|---|---|---|---|---|---|---|---|---|---|
| 1.000 | A1 | 4 | 985 | 0.388 | 0.000 | 0.000 | 0.000 | 9.710 | 0 |
| 1.000 | A6norm_w0.5 | 4 | 985 | 0.290 | 0.097 | 0.000 | 0.000 | 10.208 | 0 |
| 1.000 | A8_lam1 | 4 | 985 | 0.210 | 0.178 | 0.000 | 0.000 | 9.488 | 0 |
| 1.000 | A8_lam100 | 4 | 985 | 0.195 | 0.193 | 0.000 | 0.001 | 9.913 | 0 |
| 1.000 | A8norm_w0.5 | 4 | 985 | 0.281 | 0.107 | 0.000 | 0.000 | 9.492 | 0 |
| 1.000 | A6_lam1 | 4 | 985 | 0.109 | 0.279 | 0.000 | 0.000 | 9.374 | 0 |
| 1.000 | A6_lam100 | 4 | 985 | 0.087 | 0.301 | 0.000 | 0.000 | 9.556 | 0 |

**Detection on test (negatives = 1,000 benign test rows per seed; TPR among flipped rows)**

| eps | attack | detector | n_pos | AUROC [95% CI] | TPR at 5% FPR [95% CI] | test_fpr |
|---|---|---|---|---|---|---|
| 1.000 | A1 | D | 382 | 0.998 [0.996, 0.999] | 1.000 [1.000, 1.000] | 0.050 |
| 1.000 | A1 | D_plus | 382 | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 0.044 |
| 1.000 | A6norm_w0.5 | D | 286 | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 0.050 |
| 1.000 | A6norm_w0.5 | D_plus | 286 | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 0.044 |
| 1.000 | A8_lam1 | D | 207 | 0.997 [0.995, 0.999] | 1.000 [1.000, 1.000] | 0.050 |
| 1.000 | A8_lam1 | D_plus | 207 | 0.998 [0.996, 0.999] | 1.000 [1.000, 1.000] | 0.044 |
| 1.000 | A8_lam100 | D | 192 | 0.997 [0.995, 0.999] | 1.000 [1.000, 1.000] | 0.050 |
| 1.000 | A8_lam100 | D_plus | 192 | 0.998 [0.995, 0.999] | 0.995 [0.979, 1.000] | 0.044 |
| 1.000 | A8norm_w0.5 | D | 277 | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] | 0.050 |
| 1.000 | A8norm_w0.5 | D_plus | 277 | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] | 0.044 |
| 1.000 | A6_lam1 | D | 107 | 0.997 [0.995, 0.999] | 1.000 [1.000, 1.000] | 0.050 |
| 1.000 | A6_lam1 | D_plus | 107 | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 0.044 |
| 1.000 | A6_lam100 | D | 86 | 0.998 [0.995, 0.999] | 1.000 [1.000, 1.000] | 0.050 |
| 1.000 | A6_lam100 | D_plus | 86 | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 0.044 |

**Paired D_plus minus D (same rows, paired bootstrap)**

| eps | attack | n_pos | TPR D_plus - D [95% CI] | AUROC D_plus - D [95% CI] |
|---|---|---|---|---|
| 1.000 | A1 | 382 | 0.000 [0.000, 0.000] | 0.001 [0.000, 0.001] |
| 1.000 | A6norm_w0.5 | 286 | 0.000 [0.000, 0.000] | 0.000 [-0.000, 0.000] |
| 1.000 | A8_lam1 | 207 | 0.000 [0.000, 0.000] | 0.001 [-0.000, 0.002] |
| 1.000 | A8_lam100 | 192 | -0.005 [-0.016, 0.000] | 0.000 [-0.001, 0.001] |
| 1.000 | A8norm_w0.5 | 277 | 0.000 [0.000, 0.000] | 0.000 [-0.000, 0.000] |
| 1.000 | A6_lam1 | 107 | 0.000 [0.000, 0.000] | 0.001 [0.000, 0.003] |
| 1.000 | A6_lam100 | 86 | 0.000 [0.000, 0.000] | 0.001 [0.000, 0.003] |

**PRIMARY: equal attacker effort, oracle union per defender** (D attacked by A1 + A6 x 3, D_plus by A1 + A8 x 3; a source row counts as evaded if ANY candidate aimed at that defender flips it to benign and stays below that defender's threshold; attacker with query access; paired bootstrap over source rows within seed)

| eps | seeds | n_source_rows | union_flipped_D_candidates | union_flipped_Dplus_candidates | succ_undet_union_D | succ_undet_union_Dplus | D_plus - D [95% CI] |
|---|---|---|---|---|---|---|---|
| 1.000 | seed 4 | 985 | 0.458 | 0.462 | 0.000 | 0.001 | 0.001 [0.000, 0.003] |

**Secondary: union of all 7 candidates under each detector.** This comparison is ASYMMETRIC: the A6 candidates are aimed at D and the A8 candidates at D_plus, so each detector also faces candidates that were not optimised against it.

| eps | seeds | candidates | n_source_rows | union_flipped | succ_undet_union_D | succ_undet_union_Dplus | D_plus - D [95% CI] |
|---|---|---|---|---|---|---|---|
| 1.000 | seed 4 | A1 + A6 x 3 + A8 x 3 (both detectors face all 7) | 985 | 0.473 | 0.000 | 0.001 | 0.001 [0.000, 0.003] |

**Per source class: equal-effort union** (n = rows per seed)

| eps | class | n | union_flipped_A1_A6 | union_flipped_A1_A8 | union_undet_D | union_undet_Dplus | flag |
|---|---|---|---|---|---|---|---|
| 1.000 | bot | 150.000 | 0.007 | 0.027 | 0.000 | 0.000 |  |
| 1.000 | ddos | 150.000 | 0.833 | 0.813 | 0.000 | 0.007 |  |
| 1.000 | dos_goldeneye | 150.000 | 0.013 | 0.020 | 0.000 | 0.000 |  |
| 1.000 | dos_hulk | 150.000 | 0.973 | 0.953 | 0.000 | 0.000 |  |
| 1.000 | dos_slowloris | 150.000 | 0.007 | 0.007 | 0.000 | 0.000 |  |
| 1.000 | ssh_patator | 150.000 | 0.927 | 0.973 | 0.000 | 0.000 |  |
| 1.000 | webattack | 85.000 | 0.435 | 0.424 | 0.000 | 0.000 | n < 100 |

**Per source class: A1, A6 lambda 1, A8 lambda 1** (n_per_seed = rows per seed)

| eps | attack | class | n_rows | n_per_seed | success | succ_undet_D | succ_undet_Dplus | tpr_D | tpr_Dplus | seed_range_succ_undet_D | seed_range_succ_undet_Dplus | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.000 | A1 | bot | 150 | 150 | 0.007 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | ddos | 150 | 150 | 0.640 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_goldeneye | 150 | 150 | 0.013 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_hulk | 150 | 150 | 0.927 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_slowloris | 150 | 150 | 0.007 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | ssh_patator | 150 | 150 | 0.713 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | webattack | 85 | 85 | 0.424 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
| 1.000 | A6_lam1 | bot | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | ddos | 150 | 150 | 0.227 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | dos_goldeneye | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | dos_hulk | 150 | 150 | 0.187 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | dos_slowloris | 150 | 150 | 0.007 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | ssh_patator | 150 | 150 | 0.267 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | webattack | 85 | 85 | 0.047 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
| 1.000 | A8_lam1 | bot | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | ddos | 150 | 150 | 0.607 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | dos_goldeneye | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | dos_hulk | 150 | 150 | 0.167 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | dos_slowloris | 150 | 150 | 0.007 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | ssh_patator | 150 | 150 | 0.513 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | webattack | 85 | 85 | 0.153 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
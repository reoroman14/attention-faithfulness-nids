
---

## 2026-12-01 12:17: Stage 7e (2018): seed 5 (30 min this session)

Seeds [5]. Source rows: Stage 7d rows (150 per attack class, webattack 85, dos_slowloris non-near-duplicate rows only); negatives: 1,000 genuine benign test rows per seed; defenders trained on validation only. Pooled tables carry the per-seed range (min to max) where several seeds are included. 0 invalid constrained rows everywhere (the run stops otherwise).

**A8 stand-in quality (VALIDATION rows: val benign predicted benign + val A1 eps 1 rows that flip; median R^2 per seed )**

| feature | r2 | spearman | r2_range | spearman_range |
|---|---|---|---|---|

**Defenders (validation only)**

| seed | eps | n_val_src | n_val_pos | val_auroc_D | val_auroc_Dplus | thr_D | thr_Dplus | D_coef_msp | D_coef_margin | D_coef_mahalanobis_benign | D_coef_knn5_benign | Dplus_coef_abs_sum_consistency | Dplus_coef_abs_sum_baselines |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | 1.000 | 684 | 248 | 0.986 | 0.997 | 0.109 | -2.160 | -0.132 | 0.629 | 0.478 | 1.921 | 20.833 | 3.944 |

**Attacks: success, success AND undetected, cost vs A1**

| eps | attack | seeds | n_rows | evasion_success | cost_vs_A1 | succ_undet_D | succ_undet_Dplus | median_margin_flipped | invalid_rows |
|---|---|---|---|---|---|---|---|---|---|
| 1.000 | A1 | 5 | 985 | 0.323 | 0.000 | 0.001 | 0.000 | 10.767 | 0 |
| 1.000 | A6norm_w0.5 | 5 | 985 | 0.376 | -0.053 | 0.119 | 0.029 | 10.767 | 0 |
| 1.000 | A8_lam1 | 5 | 985 | 0.283 | 0.040 | 0.079 | 0.066 | 11.636 | 0 |
| 1.000 | A8_lam100 | 5 | 985 | 0.243 | 0.080 | 0.079 | 0.050 | 11.039 | 0 |
| 1.000 | A8norm_w0.5 | 5 | 985 | 0.323 | 0.000 | 0.036 | 0.077 | 10.597 | 0 |
| 1.000 | A6_lam1 | 5 | 985 | 0.330 | -0.007 | 0.026 | 0.002 | 11.399 | 0 |
| 1.000 | A6_lam100 | 5 | 985 | 0.130 | 0.193 | 0.041 | 0.007 | 11.384 | 0 |

**Detection on test (negatives = 1,000 benign test rows per seed; TPR among flipped rows)**

| eps | attack | detector | n_pos | AUROC [95% CI] | TPR at 5% FPR [95% CI] | test_fpr |
|---|---|---|---|---|---|---|
| 1.000 | A1 | D | 318 | 0.985 [0.980, 0.991] | 0.997 [0.991, 1.000] | 0.053 |
| 1.000 | A1 | D_plus | 318 | 0.997 [0.994, 0.999] | 1.000 [1.000, 1.000] | 0.043 |
| 1.000 | A6norm_w0.5 | D | 370 | 0.968 [0.959, 0.975] | 0.684 [0.638, 0.730] | 0.053 |
| 1.000 | A6norm_w0.5 | D_plus | 370 | 0.986 [0.981, 0.990] | 0.922 [0.892, 0.949] | 0.043 |
| 1.000 | A8_lam1 | D | 279 | 0.964 [0.955, 0.973] | 0.720 [0.670, 0.771] | 0.053 |
| 1.000 | A8_lam1 | D_plus | 279 | 0.961 [0.951, 0.970] | 0.767 [0.720, 0.814] | 0.043 |
| 1.000 | A8_lam100 | D | 239 | 0.963 [0.953, 0.971] | 0.674 [0.619, 0.728] | 0.053 |
| 1.000 | A8_lam100 | D_plus | 239 | 0.962 [0.949, 0.973] | 0.795 [0.741, 0.845] | 0.043 |
| 1.000 | A8norm_w0.5 | D | 318 | 0.976 [0.968, 0.983] | 0.890 [0.852, 0.925] | 0.053 |
| 1.000 | A8norm_w0.5 | D_plus | 318 | 0.961 [0.950, 0.970] | 0.761 [0.714, 0.805] | 0.043 |
| 1.000 | A6_lam1 | D | 325 | 0.980 [0.974, 0.986] | 0.920 [0.892, 0.951] | 0.053 |
| 1.000 | A6_lam1 | D_plus | 325 | 0.997 [0.994, 0.999] | 0.994 [0.985, 1.000] | 0.043 |
| 1.000 | A6_lam100 | D | 128 | 0.967 [0.957, 0.976] | 0.688 [0.609, 0.766] | 0.053 |
| 1.000 | A6_lam100 | D_plus | 128 | 0.988 [0.982, 0.993] | 0.945 [0.898, 0.977] | 0.043 |

**Paired D_plus minus D (same rows, paired bootstrap)**

| eps | attack | n_pos | TPR D_plus - D [95% CI] | AUROC D_plus - D [95% CI] |
|---|---|---|---|---|
| 1.000 | A1 | 318 | 0.003 [0.000, 0.009] | 0.011 [0.007, 0.016] |
| 1.000 | A6norm_w0.5 | 370 | 0.238 [0.195, 0.281] | 0.018 [0.012, 0.025] |
| 1.000 | A8_lam1 | 279 | 0.047 [-0.007, 0.104] | -0.003 [-0.013, 0.008] |
| 1.000 | A8_lam100 | 239 | 0.121 [0.071, 0.172] | -0.000 [-0.012, 0.011] |
| 1.000 | A8norm_w0.5 | 318 | -0.129 [-0.167, -0.091] | -0.014 [-0.024, -0.005] |
| 1.000 | A6_lam1 | 325 | 0.074 [0.049, 0.102] | 0.017 [0.011, 0.022] |
| 1.000 | A6_lam100 | 128 | 0.258 [0.179, 0.336] | 0.021 [0.013, 0.029] |

**PRIMARY: equal attacker effort, oracle union per defender** (D attacked by A1 + A6 x 3, D_plus by A1 + A8 x 3; a source row counts as evaded if ANY candidate aimed at that defender flips it to benign and stays below that defender's threshold; attacker with query access; paired bootstrap over source rows within seed)

| eps | seeds | n_source_rows | union_flipped_D_candidates | union_flipped_Dplus_candidates | succ_undet_union_D | succ_undet_union_Dplus | D_plus - D [95% CI] |
|---|---|---|---|---|---|---|---|
| 1.000 | seed 5 | 985 | 0.494 | 0.499 | 0.151 | 0.117 | -0.035 [-0.053, -0.015] |

**Secondary: union of all 7 candidates under each detector.** This comparison is ASYMMETRIC: the A6 candidates are aimed at D and the A8 candidates at D_plus, so each detector also faces candidates that were not optimised against it.

| eps | seeds | candidates | n_source_rows | union_flipped | succ_undet_union_D | succ_undet_union_Dplus | D_plus - D [95% CI] |
|---|---|---|---|---|---|---|---|
| 1.000 | seed 5 | A1 + A6 x 3 + A8 x 3 (both detectors face all 7) | 985 | 0.528 | 0.187 | 0.128 | -0.059 [-0.076, -0.042] |

**Per source class: equal-effort union** (n = rows per seed)

| eps | class | n | union_flipped_A1_A6 | union_flipped_A1_A8 | union_undet_D | union_undet_Dplus | flag |
|---|---|---|---|---|---|---|---|
| 1.000 | bot | 150.000 | 0.787 | 0.927 | 0.707 | 0.700 |  |
| 1.000 | ddos | 150.000 | 0.813 | 0.787 | 0.280 | 0.060 |  |
| 1.000 | dos_goldeneye | 150.000 | 0.033 | 0.027 | 0.000 | 0.000 |  |
| 1.000 | dos_hulk | 150.000 | 0.333 | 0.260 | 0.000 | 0.000 |  |
| 1.000 | dos_slowloris | 150.000 | 0.007 | 0.007 | 0.007 | 0.007 |  |
| 1.000 | ssh_patator | 150.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | webattack | 85.000 | 0.482 | 0.482 | 0.000 | 0.000 | n < 100 |

**Per source class: A1, A6 lambda 1, A8 lambda 1** (n_per_seed = rows per seed)

| eps | attack | class | n_rows | n_per_seed | success | succ_undet_D | succ_undet_Dplus | tpr_D | tpr_Dplus | seed_range_succ_undet_D | seed_range_succ_undet_Dplus | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.000 | A1 | bot | 150 | 150 | 0.247 | 0.007 | 0.000 | 0.973 | 1.000 | 0.007 | 0.000 |  |
| 1.000 | A1 | ddos | 150 | 150 | 0.440 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_goldeneye | 150 | 150 | 0.027 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_hulk | 150 | 150 | 0.220 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_slowloris | 150 | 150 | 0.007 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | ssh_patator | 150 | 150 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | webattack | 85 | 85 | 0.318 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
| 1.000 | A6_lam1 | bot | 150 | 150 | 0.153 | 0.133 | 0.013 | 0.130 | 0.913 | 0.133 | 0.013 |  |
| 1.000 | A6_lam1 | ddos | 150 | 150 | 0.627 | 0.033 | 0.000 | 0.947 | 1.000 | 0.033 | 0.000 |  |
| 1.000 | A6_lam1 | dos_goldeneye | 150 | 150 | 0.020 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | dos_hulk | 150 | 150 | 0.153 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | dos_slowloris | 150 | 150 | 0.007 | 0.007 | 0.000 | 0.000 | 1.000 | 0.007 | 0.000 |  |
| 1.000 | A6_lam1 | ssh_patator | 150 | 150 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | webattack | 85 | 85 | 0.365 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
| 1.000 | A8_lam1 | bot | 150 | 150 | 0.727 | 0.413 | 0.400 | 0.431 | 0.450 | 0.413 | 0.400 |  |
| 1.000 | A8_lam1 | ddos | 150 | 150 | 0.620 | 0.100 | 0.027 | 0.839 | 0.957 | 0.100 | 0.027 |  |
| 1.000 | A8_lam1 | dos_goldeneye | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | dos_hulk | 150 | 150 | 0.007 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | dos_slowloris | 150 | 150 | 0.007 | 0.007 | 0.007 | 0.000 | 0.000 | 0.007 | 0.007 |  |
| 1.000 | A8_lam1 | ssh_patator | 150 | 150 | 0.300 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | webattack | 85 | 85 | 0.353 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
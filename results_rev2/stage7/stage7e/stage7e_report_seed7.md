
---

## 2026-12-01 22:01: Stage 7e (2018): seed 7 (35 min this session)

Seeds [7]. Source rows: Stage 7d rows (150 per attack class, webattack 85, dos_slowloris non-near-duplicate rows only); negatives: 1,000 genuine benign test rows per seed; defenders trained on validation only. Pooled tables carry the per-seed range (min to max) where several seeds are included. 0 invalid constrained rows everywhere (the run stops otherwise).

**A8 stand-in quality (VALIDATION rows: val benign predicted benign + val A1 eps 1 rows that flip; median R^2 per seed )**

| feature | r2 | spearman | r2_range | spearman_range |
|---|---|---|---|---|

**Defenders (validation only)**

| seed | eps | n_val_src | n_val_pos | val_auroc_D | val_auroc_Dplus | thr_D | thr_Dplus | D_coef_msp | D_coef_margin | D_coef_mahalanobis_benign | D_coef_knn5_benign | Dplus_coef_abs_sum_consistency | Dplus_coef_abs_sum_baselines |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 7 | 1.000 | 684 | 534 | 0.992 | 0.996 | -1.201 | -2.932 | -1.121 | 2.574 | -1.685 | 3.433 | 15.597 | 7.725 |

**Attacks: success, success AND undetected, cost vs A1**

| eps | attack | seeds | n_rows | evasion_success | cost_vs_A1 | succ_undet_D | succ_undet_Dplus | median_margin_flipped | invalid_rows |
|---|---|---|---|---|---|---|---|---|---|
| 1.000 | A1 | 7 | 985 | 0.770 | 0.000 | 0.003 | 0.000 | 12.514 | 0 |
| 1.000 | A6norm_w0.5 | 7 | 985 | 0.734 | 0.036 | 0.077 | 0.007 | 10.728 | 0 |
| 1.000 | A8_lam1 | 7 | 985 | 0.547 | 0.222 | 0.040 | 0.014 | 12.355 | 0 |
| 1.000 | A8_lam100 | 7 | 985 | 0.491 | 0.278 | 0.040 | 0.015 | 12.330 | 0 |
| 1.000 | A8norm_w0.5 | 7 | 985 | 0.795 | -0.025 | 0.006 | 0.007 | 10.906 | 0 |
| 1.000 | A6_lam1 | 7 | 985 | 0.450 | 0.320 | 0.049 | 0.004 | 12.622 | 0 |
| 1.000 | A6_lam100 | 7 | 985 | 0.396 | 0.374 | 0.032 | 0.003 | 12.558 | 0 |

**Detection on test (negatives = 1,000 benign test rows per seed; TPR among flipped rows)**

| eps | attack | detector | n_pos | AUROC [95% CI] | TPR at 5% FPR [95% CI] | test_fpr |
|---|---|---|---|---|---|---|
| 1.000 | A1 | D | 758 | 0.994 [0.991, 0.997] | 0.996 [0.991, 1.000] | 0.048 |
| 1.000 | A1 | D_plus | 758 | 0.998 [0.997, 0.999] | 1.000 [1.000, 1.000] | 0.047 |
| 1.000 | A6norm_w0.5 | D | 723 | 0.979 [0.971, 0.986] | 0.895 [0.873, 0.917] | 0.048 |
| 1.000 | A6norm_w0.5 | D_plus | 723 | 0.995 [0.992, 0.998] | 0.990 [0.983, 0.997] | 0.047 |
| 1.000 | A8_lam1 | D | 539 | 0.965 [0.952, 0.978] | 0.928 [0.905, 0.950] | 0.048 |
| 1.000 | A8_lam1 | D_plus | 539 | 0.989 [0.985, 0.993] | 0.974 [0.961, 0.987] | 0.047 |
| 1.000 | A8_lam100 | D | 484 | 0.961 [0.946, 0.973] | 0.919 [0.895, 0.942] | 0.048 |
| 1.000 | A8_lam100 | D_plus | 484 | 0.988 [0.983, 0.992] | 0.969 [0.954, 0.983] | 0.047 |
| 1.000 | A8norm_w0.5 | D | 783 | 0.993 [0.988, 0.998] | 0.992 [0.986, 0.997] | 0.048 |
| 1.000 | A8norm_w0.5 | D_plus | 783 | 0.998 [0.996, 0.999] | 0.991 [0.983, 0.997] | 0.047 |
| 1.000 | A6_lam1 | D | 443 | 0.973 [0.963, 0.982] | 0.892 [0.862, 0.919] | 0.048 |
| 1.000 | A6_lam1 | D_plus | 443 | 0.992 [0.988, 0.996] | 0.991 [0.980, 0.998] | 0.047 |
| 1.000 | A6_lam100 | D | 390 | 0.972 [0.959, 0.983] | 0.918 [0.890, 0.944] | 0.048 |
| 1.000 | A6_lam100 | D_plus | 390 | 0.994 [0.990, 0.997] | 0.992 [0.985, 1.000] | 0.047 |

**Paired D_plus minus D (same rows, paired bootstrap)**

| eps | attack | n_pos | TPR D_plus - D [95% CI] | AUROC D_plus - D [95% CI] |
|---|---|---|---|---|
| 1.000 | A1 | 758 | 0.004 [0.000, 0.009] | 0.004 [0.002, 0.006] |
| 1.000 | A6norm_w0.5 | 723 | 0.095 [0.075, 0.118] | 0.016 [0.010, 0.023] |
| 1.000 | A8_lam1 | 539 | 0.046 [0.024, 0.071] | 0.024 [0.013, 0.036] |
| 1.000 | A8_lam100 | 484 | 0.050 [0.027, 0.072] | 0.027 [0.015, 0.040] |
| 1.000 | A8norm_w0.5 | 783 | -0.001 [-0.006, 0.003] | 0.004 [0.001, 0.008] |
| 1.000 | A6_lam1 | 443 | 0.099 [0.070, 0.129] | 0.019 [0.011, 0.027] |
| 1.000 | A6_lam100 | 390 | 0.074 [0.049, 0.103] | 0.022 [0.012, 0.033] |

**PRIMARY: equal attacker effort, oracle union per defender** (D attacked by A1 + A6 x 3, D_plus by A1 + A8 x 3; a source row counts as evaded if ANY candidate aimed at that defender flips it to benign and stays below that defender's threshold; attacker with query access; paired bootstrap over source rows within seed)

| eps | seeds | n_source_rows | union_flipped_D_candidates | union_flipped_Dplus_candidates | succ_undet_union_D | succ_undet_union_Dplus | D_plus - D [95% CI] |
|---|---|---|---|---|---|---|---|
| 1.000 | seed 7 | 985 | 0.868 | 0.875 | 0.102 | 0.026 | -0.075 [-0.095, -0.055] |

**Secondary: union of all 7 candidates under each detector.** This comparison is ASYMMETRIC: the A6 candidates are aimed at D and the A8 candidates at D_plus, so each detector also faces candidates that were not optimised against it.

| eps | seeds | candidates | n_source_rows | union_flipped | succ_undet_union_D | succ_undet_union_Dplus | D_plus - D [95% CI] |
|---|---|---|---|---|---|---|---|
| 1.000 | seed 7 | A1 + A6 x 3 + A8 x 3 (both detectors face all 7) | 985 | 0.903 | 0.119 | 0.038 | -0.081 [-0.101, -0.062] |

**Per source class: equal-effort union** (n = rows per seed)

| eps | class | n | union_flipped_A1_A6 | union_flipped_A1_A8 | union_undet_D | union_undet_Dplus | flag |
|---|---|---|---|---|---|---|---|
| 1.000 | bot | 150.000 | 0.993 | 0.993 | 0.000 | 0.000 |  |
| 1.000 | ddos | 150.000 | 0.720 | 0.793 | 0.340 | 0.020 |  |
| 1.000 | dos_goldeneye | 150.000 | 0.980 | 0.987 | 0.253 | 0.047 |  |
| 1.000 | dos_hulk | 150.000 | 0.987 | 0.987 | 0.067 | 0.020 |  |
| 1.000 | dos_slowloris | 150.000 | 0.753 | 0.720 | 0.007 | 0.007 |  |
| 1.000 | ssh_patator | 150.000 | 1.000 | 1.000 | 0.000 | 0.080 |  |
| 1.000 | webattack | 85.000 | 0.471 | 0.471 | 0.000 | 0.000 | n < 100 |

**Per source class: A1, A6 lambda 1, A8 lambda 1** (n_per_seed = rows per seed)

| eps | attack | class | n_rows | n_per_seed | success | succ_undet_D | succ_undet_Dplus | tpr_D | tpr_Dplus | seed_range_succ_undet_D | seed_range_succ_undet_Dplus | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.000 | A1 | bot | 150 | 150 | 0.987 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | ddos | 150 | 150 | 0.613 | 0.020 | 0.000 | 0.967 | 1.000 | 0.020 | 0.000 |  |
| 1.000 | A1 | dos_goldeneye | 150 | 150 | 0.933 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_hulk | 150 | 150 | 0.980 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_slowloris | 150 | 150 | 0.273 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | ssh_patator | 150 | 150 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | webattack | 85 | 85 | 0.471 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
| 1.000 | A6_lam1 | bot | 150 | 150 | 0.093 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | ddos | 150 | 150 | 0.380 | 0.187 | 0.000 | 0.509 | 1.000 | 0.187 | 0.000 |  |
| 1.000 | A6_lam1 | dos_goldeneye | 150 | 150 | 0.533 | 0.107 | 0.000 | 0.800 | 1.000 | 0.107 | 0.000 |  |
| 1.000 | A6_lam1 | dos_hulk | 150 | 150 | 0.533 | 0.027 | 0.020 | 0.950 | 0.962 | 0.027 | 0.020 |  |
| 1.000 | A6_lam1 | dos_slowloris | 150 | 150 | 0.187 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | ssh_patator | 150 | 150 | 1.000 | 0.000 | 0.007 | 1.000 | 0.993 | 0.000 | 0.007 |  |
| 1.000 | A6_lam1 | webattack | 85 | 85 | 0.400 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
| 1.000 | A8_lam1 | bot | 150 | 150 | 0.127 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | ddos | 150 | 150 | 0.260 | 0.073 | 0.007 | 0.718 | 0.974 | 0.073 | 0.007 |  |
| 1.000 | A8_lam1 | dos_goldeneye | 150 | 150 | 0.727 | 0.180 | 0.020 | 0.752 | 0.972 | 0.180 | 0.020 |  |
| 1.000 | A8_lam1 | dos_hulk | 150 | 150 | 0.967 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | dos_slowloris | 150 | 150 | 0.260 | 0.007 | 0.007 | 0.974 | 0.974 | 0.007 | 0.007 |  |
| 1.000 | A8_lam1 | ssh_patator | 150 | 150 | 1.000 | 0.000 | 0.060 | 1.000 | 0.940 | 0.000 | 0.060 |  |
| 1.000 | A8_lam1 | webattack | 85 | 85 | 0.447 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
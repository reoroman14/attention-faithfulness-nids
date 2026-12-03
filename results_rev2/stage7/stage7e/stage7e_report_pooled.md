
---

## 2026-12-02 06:46: Stage 7e (2018): pooled over seeds [9]

Seeds [9]. Source rows: Stage 7d rows (150 per attack class, webattack 85, dos_slowloris non-near-duplicate rows only); negatives: 1,000 genuine benign test rows per seed; defenders trained on validation only. Pooled tables carry the per-seed range (min to max) where several seeds are included. 0 invalid constrained rows everywhere (the run stops otherwise).

**A8 stand-in quality (VALIDATION rows: val benign predicted benign + val A1 eps 1 rows that flip; median R^2 per seed 3: 0.883)**

| feature | r2 | spearman | r2_range | spearman_range |
|---|---|---|---|---|
| rollout_gxi_spearman | 0.873 | 0.921 | 0.873 | 0.921 |
| rollout_gxi_jacc10 | 0.616 | 0.828 | 0.616 | 0.828 |
| rollout_gxi_cos | 1.000 | 1.000 | 1.000 | 1.000 |
| rollout_ig20_spearman | 0.900 | 0.942 | 0.900 | 0.942 |
| rollout_ig20_jacc10 | 0.704 | 0.819 | 0.704 | 0.819 |
| rollout_ig20_cos | 0.964 | 0.978 | 0.964 | 0.978 |
| attnmean_gxi_spearman | 0.847 | 0.876 | 0.847 | 0.876 |
| attnmean_gxi_jacc10 | 0.686 | 0.856 | 0.686 | 0.856 |
| attnmean_gxi_cos | 1.000 | 1.000 | 1.000 | 1.000 |
| attnmean_ig20_spearman | 0.893 | 0.928 | 0.893 | 0.928 |
| attnmean_ig20_jacc10 | 0.702 | 0.835 | 0.702 | 0.835 |
| attnmean_ig20_cos | 0.974 | 0.986 | 0.974 | 0.986 |

**Defenders (validation only)**

| seed | eps | n_val_src | n_val_pos | val_auroc_D | val_auroc_Dplus | thr_D | thr_Dplus | D_coef_msp | D_coef_margin | D_coef_mahalanobis_benign | D_coef_knn5_benign | Dplus_coef_abs_sum_consistency | Dplus_coef_abs_sum_baselines |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9 | 1.000 | 684 | 365 | 0.987 | 0.996 | -0.597 | -2.094 | -0.323 | 1.136 | -1.015 | 2.923 | 13.140 | 5.173 |

**Attacks: success, success AND undetected, cost vs A1**

| eps | attack | seeds | n_rows | evasion_success | cost_vs_A1 | succ_undet_D | succ_undet_Dplus | median_margin_flipped | invalid_rows |
|---|---|---|---|---|---|---|---|---|---|
| 1.000 | A1 | 9 | 985 | 0.524 | 0.000 | 0.000 | 0.005 | 7.019 | 0 |
| 1.000 | A6norm_w0.5 | 9 | 985 | 0.484 | 0.040 | 0.085 | 0.030 | 7.027 | 0 |
| 1.000 | A8_lam1 | 9 | 985 | 0.209 | 0.315 | 0.015 | 0.024 | 6.811 | 0 |
| 1.000 | A8_lam100 | 9 | 985 | 0.108 | 0.416 | 0.013 | 0.026 | 6.263 | 0 |
| 1.000 | A8norm_w0.5 | 9 | 985 | 0.449 | 0.075 | 0.021 | 0.059 | 6.922 | 0 |
| 1.000 | A6_lam1 | 9 | 985 | 0.180 | 0.344 | 0.066 | 0.049 | 7.326 | 0 |
| 1.000 | A6_lam100 | 9 | 985 | 0.114 | 0.410 | 0.067 | 0.061 | 7.336 | 0 |

**Detection on test (negatives = 1,000 benign test rows per seed; TPR among flipped rows)**

| eps | attack | detector | n_pos | AUROC [95% CI] | TPR at 5% FPR [95% CI] | test_fpr |
|---|---|---|---|---|---|---|
| 1.000 | A1 | D | 516 | 0.988 [0.982, 0.993] | 1.000 [1.000, 1.000] | 0.042 |
| 1.000 | A1 | D_plus | 516 | 0.995 [0.991, 0.997] | 0.990 [0.981, 0.998] | 0.041 |
| 1.000 | A6norm_w0.5 | D | 477 | 0.980 [0.972, 0.986] | 0.824 [0.790, 0.857] | 0.042 |
| 1.000 | A6norm_w0.5 | D_plus | 477 | 0.986 [0.980, 0.991] | 0.937 [0.916, 0.958] | 0.041 |
| 1.000 | A8_lam1 | D | 206 | 0.982 [0.975, 0.989] | 0.927 [0.888, 0.961] | 0.042 |
| 1.000 | A8_lam1 | D_plus | 206 | 0.978 [0.968, 0.987] | 0.883 [0.840, 0.932] | 0.041 |
| 1.000 | A8_lam100 | D | 106 | 0.979 [0.971, 0.986] | 0.877 [0.811, 0.934] | 0.042 |
| 1.000 | A8_lam100 | D_plus | 106 | 0.937 [0.902, 0.966] | 0.755 [0.679, 0.830] | 0.041 |
| 1.000 | A8norm_w0.5 | D | 442 | 0.983 [0.977, 0.988] | 0.952 [0.932, 0.971] | 0.042 |
| 1.000 | A8norm_w0.5 | D_plus | 442 | 0.981 [0.973, 0.987] | 0.869 [0.837, 0.900] | 0.041 |
| 1.000 | A6_lam1 | D | 177 | 0.965 [0.955, 0.974] | 0.633 [0.565, 0.701] | 0.042 |
| 1.000 | A6_lam1 | D_plus | 177 | 0.930 [0.906, 0.952] | 0.729 [0.667, 0.791] | 0.041 |
| 1.000 | A6_lam100 | D | 112 | 0.954 [0.942, 0.966] | 0.411 [0.330, 0.509] | 0.042 |
| 1.000 | A6_lam100 | D_plus | 112 | 0.855 [0.813, 0.892] | 0.464 [0.375, 0.545] | 0.041 |

**Paired D_plus minus D (same rows, paired bootstrap)**

| eps | attack | n_pos | TPR D_plus - D [95% CI] | AUROC D_plus - D [95% CI] |
|---|---|---|---|---|
| 1.000 | A1 | 516 | -0.010 [-0.019, -0.002] | 0.007 [0.003, 0.011] |
| 1.000 | A6norm_w0.5 | 477 | 0.113 [0.086, 0.143] | 0.006 [0.001, 0.011] |
| 1.000 | A8_lam1 | 206 | -0.044 [-0.073, -0.019] | -0.004 [-0.013, 0.004] |
| 1.000 | A8_lam100 | 106 | -0.123 [-0.189, -0.066] | -0.042 [-0.075, -0.016] |
| 1.000 | A8norm_w0.5 | 442 | -0.084 [-0.115, -0.057] | -0.002 [-0.008, 0.004] |
| 1.000 | A6_lam1 | 177 | 0.096 [0.045, 0.153] | -0.035 [-0.057, -0.015] |
| 1.000 | A6_lam100 | 112 | 0.054 [-0.027, 0.125] | -0.099 [-0.143, -0.063] |

**PRIMARY: equal attacker effort, oracle union per defender** (D attacked by A1 + A6 x 3, D_plus by A1 + A8 x 3; a source row counts as evaded if ANY candidate aimed at that defender flips it to benign and stays below that defender's threshold; attacker with query access; paired bootstrap over source rows within seed)

| eps | seeds | n_source_rows | union_flipped_D_candidates | union_flipped_Dplus_candidates | succ_undet_union_D | succ_undet_union_Dplus | D_plus - D [95% CI] |
|---|---|---|---|---|---|---|---|
| 1.000 | seed 9 | 985 | 0.576 | 0.568 | 0.101 | 0.082 | -0.018 [-0.031, -0.004] |

**Secondary: union of all 7 candidates under each detector.** This comparison is ASYMMETRIC: the A6 candidates are aimed at D and the A8 candidates at D_plus, so each detector also faces candidates that were not optimised against it.

| eps | seeds | candidates | n_source_rows | union_flipped | succ_undet_union_D | succ_undet_union_Dplus | D_plus - D [95% CI] |
|---|---|---|---|---|---|---|---|
| 1.000 | seed 9 | A1 + A6 x 3 + A8 x 3 (both detectors face all 7) | 985 | 0.584 | 0.103 | 0.111 | 0.008 [-0.002, 0.018] |

**Per source class: equal-effort union** (n = rows per seed)

| eps | class | n | union_flipped_A1_A6 | union_flipped_A1_A8 | union_undet_D | union_undet_Dplus | flag |
|---|---|---|---|---|---|---|---|
| 1.000 | bot | 150.000 | 0.787 | 0.767 | 0.000 | 0.000 |  |
| 1.000 | ddos | 150.000 | 0.867 | 0.820 | 0.640 | 0.520 |  |
| 1.000 | dos_goldeneye | 150.000 | 0.913 | 0.927 | 0.000 | 0.000 |  |
| 1.000 | dos_hulk | 150.000 | 0.940 | 0.933 | 0.000 | 0.000 |  |
| 1.000 | dos_slowloris | 150.000 | 0.007 | 0.007 | 0.000 | 0.000 |  |
| 1.000 | ssh_patator | 150.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| 1.000 | webattack | 85.000 | 0.471 | 0.482 | 0.035 | 0.035 | n < 100 |

**Per source class: A1, A6 lambda 1, A8 lambda 1** (n_per_seed = rows per seed)

| eps | attack | class | n_rows | n_per_seed | success | succ_undet_D | succ_undet_Dplus | tpr_D | tpr_Dplus | seed_range_succ_undet_D | seed_range_succ_undet_Dplus | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.000 | A1 | bot | 150 | 150 | 0.760 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | ddos | 150 | 150 | 0.760 | 0.000 | 0.033 | 1.000 | 0.956 | 0.000 | 0.033 |  |
| 1.000 | A1 | dos_goldeneye | 150 | 150 | 0.820 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_hulk | 150 | 150 | 0.827 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_slowloris | 150 | 150 | 0.007 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | ssh_patator | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A1 | webattack | 85 | 85 | 0.471 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
| 1.000 | A6_lam1 | bot | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | ddos | 150 | 150 | 0.507 | 0.413 | 0.300 | 0.184 | 0.408 | 0.413 | 0.300 |  |
| 1.000 | A6_lam1 | dos_goldeneye | 150 | 150 | 0.360 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | dos_hulk | 150 | 150 | 0.080 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | dos_slowloris | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | ssh_patator | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | webattack | 85 | 85 | 0.412 | 0.035 | 0.035 | 0.914 | 0.914 | 0.035 | 0.035 | n < 100 |
| 1.000 | A8_lam1 | bot | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | ddos | 150 | 150 | 0.173 | 0.093 | 0.147 | 0.462 | 0.154 | 0.093 | 0.147 |  |
| 1.000 | A8_lam1 | dos_goldeneye | 150 | 150 | 0.433 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | dos_hulk | 150 | 150 | 0.647 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | dos_slowloris | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | ssh_patator | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | webattack | 85 | 85 | 0.212 | 0.012 | 0.024 | 0.944 | 0.889 | 0.012 | 0.024 | n < 100 |

**2017 vs 2018 headline (eps 1.0)**. 2017: Stage 6 FINAL rows (A1, A6; seeds 0, 1, 2) and Stage 6e rows (A8; seeds 0 and 2 only), scored with the saved 2017 defenders; recomputed on all 10 classes and on the 7 common classes. 'range' = per-seed min to max; the equal-effort union uses the seeds where A8 exists (2017: 0 and 2).

| quantity (eps 1.0) | 2017 all 10 classes | 2017 range | 2017 note | 2017 common 7 | 2017 common 7 range | 2017 common 7 note | 2018 | 2018 range | 2018 note | same sign (2017 common 7 vs 2018) |
|---|---|---|---|---|---|---|---|---|---|---|
| succ_undet_D under strongest A6 | 0.141 | 0.089 to 0.211 | A6_lam1 | 0.185 | 0.127 to 0.250 | A6_lam1 | 0.085 | 0.085 | A6norm_w0.5 | True |
| succ_undet_Dplus under strongest A8 | 0.108 | 0.048 to 0.226 | A8_lam1 | 0.132 | 0.060 to 0.267 | A8_lam1 | 0.059 | 0.059 | A8norm_w0.5 | True |
| TPR D_plus - D on A6_lam1 rows | 0.145 | 0.044 to 0.259 | CI [0.127, 0.161], n_pos 2211 | 0.199 | 0.075 to 0.311 | CI [0.178, 0.221], n_pos 1669 | 0.096 | 0.096 | CI [0.045, 0.147], n_pos 177 | True |
| TPR D_plus - D on A6_lam100 rows | 0.129 | 0.023 to 0.268 | CI [0.103, 0.152], n_pos 1447 | 0.197 | 0.034 to 0.299 | CI [0.168, 0.227], n_pos 1070 | 0.054 | 0.054 | CI [-0.018, 0.125], n_pos 112 | True |
| TPR D_plus - D on A6norm_w0.5 rows | 0.110 | 0.068 to 0.132 | CI [0.096, 0.122], n_pos 2916 | 0.167 | 0.101 to 0.200 | CI [0.151, 0.183], n_pos 2045 | 0.113 | 0.113 | CI [0.086, 0.140], n_pos 477 | True |
| TPR D_plus - D on A8_lam1 rows | -0.014 | -0.142 to 0.099 | CI [-0.031, 0.002], n_pos 2422 | 0.016 | -0.129 to 0.143 | CI [-0.006, 0.041], n_pos 1773 | -0.044 | -0.044 | CI [-0.073, -0.019], n_pos 206 | False |
| TPR D_plus - D on A8_lam100 rows | -0.052 | -0.173 to 0.085 | CI [-0.071, -0.031], n_pos 2038 | -0.047 | -0.209 to 0.130 | CI [-0.075, -0.023], n_pos 1485 | -0.123 | -0.123 | CI [-0.189, -0.066], n_pos 106 | True |
| TPR D_plus - D on A8norm_w0.5 rows | -0.028 | -0.137 to 0.057 | CI [-0.042, -0.014], n_pos 2914 | -0.012 | -0.141 to 0.109 | CI [-0.031, 0.008], n_pos 2061 | -0.084 | -0.084 | CI [-0.115, -0.057], n_pos 442 | True |
| equal-effort union: succ_undet D (A1 + A6 x 3) | 0.193 | 0.090 to 0.345 | seeds [0, 1, 2] | 0.246 | 0.128 to 0.407 | seeds [0, 1, 2] | 0.101 | 0.101 | seeds [9] | True |
| equal-effort union: succ_undet D_plus (A1 + A8 x 3) | 0.182 | 0.055 to 0.396 |  | 0.221 | 0.079 to 0.470 |  | 0.082 | 0.082 |  | True |
| equal-effort union: D_plus - D | -0.012 | -0.052 to 0.052 | CI [-0.022, -0.001] | -0.025 | -0.089 to 0.063 | CI [-0.039, -0.011] | -0.018 | -0.018 | CI [-0.031, -0.004] | True |

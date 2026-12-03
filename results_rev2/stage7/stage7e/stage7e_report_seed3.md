
---

## 2026-12-01 02:41: Stage 7e (2018): seed 3 (34 min this session)

Seeds [3]. Source rows: Stage 7d rows (150 per attack class, webattack 85, dos_slowloris non-near-duplicate rows only); negatives: 1,000 genuine benign test rows per seed; defenders trained on validation only. Pooled tables carry the per-seed range (min to max) where several seeds are included. 0 invalid constrained rows everywhere (the run stops otherwise).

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
| 3 | 1.000 | 684 | 500 | 0.995 | 0.999 | -0.986 | -3.105 | -1.421 | 4.232 | -0.663 | 2.122 | 15.580 | 10.751 |

**Attacks: success, success AND undetected, cost vs A1**

| eps | attack | seeds | n_rows | evasion_success | cost_vs_A1 | succ_undet_D | succ_undet_Dplus | median_margin_flipped | invalid_rows |
|---|---|---|---|---|---|---|---|---|---|
| 1.000 | A1 | 3 | 985 | 0.781 | 0.000 | 0.001 | 0.000 | 8.303 | 0 |
| 1.000 | A6norm_w0.5 | 3 | 985 | 0.796 | -0.015 | 0.022 | 0.002 | 8.369 | 0 |
| 1.000 | A8_lam1 | 3 | 985 | 0.610 | 0.171 | 0.003 | 0.026 | 7.217 | 0 |
| 1.000 | A8_lam100 | 3 | 985 | 0.587 | 0.194 | 0.002 | 0.019 | 0.520 | 0 |
| 1.000 | A8norm_w0.5 | 3 | 985 | 0.815 | -0.035 | 0.002 | 0.044 | 8.430 | 0 |
| 1.000 | A6_lam1 | 3 | 985 | 0.475 | 0.306 | 0.007 | 0.002 | 1.933 | 0 |
| 1.000 | A6_lam100 | 3 | 985 | 0.454 | 0.327 | 0.009 | 0.006 | 0.741 | 0 |

**Detection on test (negatives = 1,000 benign test rows per seed; TPR among flipped rows)**

| eps | attack | detector | n_pos | AUROC [95% CI] | TPR at 5% FPR [95% CI] | test_fpr |
|---|---|---|---|---|---|---|
| 1.000 | A1 | D | 769 | 0.996 [0.994, 0.997] | 0.999 [0.996, 1.000] | 0.061 |
| 1.000 | A1 | D_plus | 769 | 0.999 [0.998, 1.000] | 1.000 [1.000, 1.000] | 0.054 |
| 1.000 | A6norm_w0.5 | D | 784 | 0.997 [0.996, 0.998] | 0.972 [0.959, 0.983] | 0.061 |
| 1.000 | A6norm_w0.5 | D_plus | 784 | 0.999 [0.998, 1.000] | 0.997 [0.994, 1.000] | 0.054 |
| 1.000 | A8_lam1 | D | 601 | 0.998 [0.997, 0.999] | 0.995 [0.988, 1.000] | 0.061 |
| 1.000 | A8_lam1 | D_plus | 601 | 0.994 [0.990, 0.996] | 0.957 [0.940, 0.972] | 0.054 |
| 1.000 | A8_lam100 | D | 578 | 0.998 [0.998, 0.999] | 0.997 [0.991, 1.000] | 0.061 |
| 1.000 | A8_lam100 | D_plus | 578 | 0.996 [0.994, 0.997] | 0.967 [0.952, 0.981] | 0.054 |
| 1.000 | A8norm_w0.5 | D | 803 | 0.998 [0.997, 0.999] | 0.998 [0.994, 1.000] | 0.061 |
| 1.000 | A8norm_w0.5 | D_plus | 803 | 0.992 [0.990, 0.995] | 0.946 [0.930, 0.961] | 0.054 |
| 1.000 | A6_lam1 | D | 468 | 0.997 [0.996, 0.999] | 0.985 [0.972, 0.996] | 0.061 |
| 1.000 | A6_lam1 | D_plus | 468 | 0.998 [0.997, 1.000] | 0.996 [0.989, 1.000] | 0.054 |
| 1.000 | A6_lam100 | D | 447 | 0.997 [0.996, 0.999] | 0.980 [0.966, 0.993] | 0.061 |
| 1.000 | A6_lam100 | D_plus | 447 | 0.998 [0.996, 0.999] | 0.987 [0.975, 0.996] | 0.054 |

**Paired D_plus minus D (same rows, paired bootstrap)**

| eps | attack | n_pos | TPR D_plus - D [95% CI] | AUROC D_plus - D [95% CI] |
|---|---|---|---|---|
| 1.000 | A1 | 769 | 0.001 [0.000, 0.004] | 0.004 [0.002, 0.005] |
| 1.000 | A6norm_w0.5 | 784 | 0.026 [0.014, 0.038] | 0.001 [0.001, 0.002] |
| 1.000 | A8_lam1 | 601 | -0.038 [-0.055, -0.023] | -0.004 [-0.007, -0.002] |
| 1.000 | A8_lam100 | 578 | -0.029 [-0.043, -0.017] | -0.003 [-0.005, -0.001] |
| 1.000 | A8norm_w0.5 | 803 | -0.051 [-0.067, -0.035] | -0.006 [-0.009, -0.004] |
| 1.000 | A6_lam1 | 468 | 0.011 [0.002, 0.021] | 0.001 [-0.001, 0.002] |
| 1.000 | A6_lam100 | 447 | 0.007 [-0.007, 0.022] | 0.001 [-0.001, 0.002] |

**PRIMARY: equal attacker effort, oracle union per defender** (D attacked by A1 + A6 x 3, D_plus by A1 + A8 x 3; a source row counts as evaded if ANY candidate aimed at that defender flips it to benign and stays below that defender's threshold; attacker with query access; paired bootstrap over source rows within seed)

| eps | seeds | n_source_rows | union_flipped_D_candidates | union_flipped_Dplus_candidates | succ_undet_union_D | succ_undet_union_Dplus | D_plus - D [95% CI] |
|---|---|---|---|---|---|---|---|
| 1.000 | seed 3 | 985 | 0.861 | 0.880 | 0.030 | 0.053 | 0.022 [0.012, 0.034] |

**Secondary: union of all 7 candidates under each detector.** This comparison is ASYMMETRIC: the A6 candidates are aimed at D and the A8 candidates at D_plus, so each detector also faces candidates that were not optimised against it.

| eps | seeds | candidates | n_source_rows | union_flipped | succ_undet_union_D | succ_undet_union_Dplus | D_plus - D [95% CI] |
|---|---|---|---|---|---|---|---|
| 1.000 | seed 3 | A1 + A6 x 3 + A8 x 3 (both detectors face all 7) | 985 | 0.885 | 0.031 | 0.056 | 0.024 [0.014, 0.035] |

**Per source class: equal-effort union** (n = rows per seed)

| eps | class | n | union_flipped_A1_A6 | union_flipped_A1_A8 | union_undet_D | union_undet_Dplus | flag |
|---|---|---|---|---|---|---|---|
| 1.000 | bot | 150.000 | 0.960 | 0.973 | 0.000 | 0.000 |  |
| 1.000 | ddos | 150.000 | 0.773 | 0.813 | 0.200 | 0.347 |  |
| 1.000 | dos_goldeneye | 150.000 | 0.780 | 0.847 | 0.000 | 0.000 |  |
| 1.000 | dos_hulk | 150.000 | 0.980 | 0.980 | 0.000 | 0.000 |  |
| 1.000 | dos_slowloris | 150.000 | 0.920 | 0.933 | 0.000 | 0.000 |  |
| 1.000 | ssh_patator | 150.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | webattack | 85.000 | 0.424 | 0.412 | 0.000 | 0.000 | n < 100 |

**Per source class: A1, A6 lambda 1, A8 lambda 1** (n_per_seed = rows per seed)

| eps | attack | class | n_rows | n_per_seed | success | succ_undet_D | succ_undet_Dplus | tpr_D | tpr_Dplus | seed_range_succ_undet_D | seed_range_succ_undet_Dplus | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.000 | A1 | bot | 150 | 150 | 0.960 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | ddos | 150 | 150 | 0.687 | 0.007 | 0.000 | 0.990 | 1.000 | 0.007 | 0.000 |  |
| 1.000 | A1 | dos_goldeneye | 150 | 150 | 0.633 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_hulk | 150 | 150 | 0.980 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_slowloris | 150 | 150 | 0.787 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | ssh_patator | 150 | 150 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | webattack | 85 | 85 | 0.141 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
| 1.000 | A6_lam1 | bot | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | ddos | 150 | 150 | 0.200 | 0.047 | 0.013 | 0.767 | 0.933 | 0.047 | 0.013 |  |
| 1.000 | A6_lam1 | dos_goldeneye | 150 | 150 | 0.273 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | dos_hulk | 150 | 150 | 0.960 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | dos_slowloris | 150 | 150 | 0.920 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | ssh_patator | 150 | 150 | 0.680 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | webattack | 85 | 85 | 0.153 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
| 1.000 | A8_lam1 | bot | 150 | 150 | 0.033 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | ddos | 150 | 150 | 0.460 | 0.020 | 0.173 | 0.957 | 0.623 | 0.020 | 0.173 |  |
| 1.000 | A8_lam1 | dos_goldeneye | 150 | 150 | 0.573 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | dos_hulk | 150 | 150 | 0.967 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | dos_slowloris | 150 | 150 | 0.927 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | ssh_patator | 150 | 150 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | webattack | 85 | 85 | 0.082 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |

---

## 2026-12-02 02:24: Stage 7e (2018): seed 8 (27 min this session)

Seeds [8]. Source rows: Stage 7d rows (150 per attack class, webattack 85, dos_slowloris non-near-duplicate rows only); negatives: 1,000 genuine benign test rows per seed; defenders trained on validation only. Pooled tables carry the per-seed range (min to max) where several seeds are included. 0 invalid constrained rows everywhere (the run stops otherwise).

**A8 stand-in quality (VALIDATION rows: val benign predicted benign + val A1 eps 1 rows that flip; median R^2 per seed )**

| feature | r2 | spearman | r2_range | spearman_range |
|---|---|---|---|---|

**Defenders (validation only)**

| seed | eps | n_val_src | n_val_pos | val_auroc_D | val_auroc_Dplus | thr_D | thr_Dplus | D_coef_msp | D_coef_margin | D_coef_mahalanobis_benign | D_coef_knn5_benign | Dplus_coef_abs_sum_consistency | Dplus_coef_abs_sum_baselines |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 1.000 | 684 | 462 | 0.991 | 0.997 | -0.572 | -2.605 | -0.749 | 1.592 | -0.140 | 2.317 | 19.748 | 5.308 |

**Attacks: success, success AND undetected, cost vs A1**

| eps | attack | seeds | n_rows | evasion_success | cost_vs_A1 | succ_undet_D | succ_undet_Dplus | median_margin_flipped | invalid_rows |
|---|---|---|---|---|---|---|---|---|---|
| 1.000 | A1 | 8 | 985 | 0.666 | 0.000 | 0.000 | 0.000 | 5.536 | 0 |
| 1.000 | A6norm_w0.5 | 8 | 985 | 0.501 | 0.165 | 0.048 | 0.002 | 5.435 | 0 |
| 1.000 | A8_lam1 | 8 | 985 | 0.101 | 0.565 | 0.013 | 0.018 | 6.484 | 0 |
| 1.000 | A8_lam100 | 8 | 985 | 0.075 | 0.591 | 0.004 | 0.014 | 6.454 | 0 |
| 1.000 | A8norm_w0.5 | 8 | 985 | 0.556 | 0.110 | 0.005 | 0.010 | 5.388 | 0 |
| 1.000 | A6_lam1 | 8 | 985 | 0.146 | 0.520 | 0.042 | 0.002 | 6.901 | 0 |
| 1.000 | A6_lam100 | 8 | 985 | 0.113 | 0.553 | 0.039 | 0.002 | 6.957 | 0 |

**Detection on test (negatives = 1,000 benign test rows per seed; TPR among flipped rows)**

| eps | attack | detector | n_pos | AUROC [95% CI] | TPR at 5% FPR [95% CI] | test_fpr |
|---|---|---|---|---|---|---|
| 1.000 | A1 | D | 656 | 0.992 [0.989, 0.995] | 1.000 [1.000, 1.000] | 0.058 |
| 1.000 | A1 | D_plus | 656 | 0.997 [0.995, 0.999] | 1.000 [1.000, 1.000] | 0.047 |
| 1.000 | A6norm_w0.5 | D | 493 | 0.987 [0.983, 0.991] | 0.905 [0.878, 0.929] | 0.058 |
| 1.000 | A6norm_w0.5 | D_plus | 493 | 0.995 [0.992, 0.997] | 0.996 [0.990, 1.000] | 0.047 |
| 1.000 | A8_lam1 | D | 99 | 0.977 [0.969, 0.984] | 0.869 [0.808, 0.929] | 0.058 |
| 1.000 | A8_lam1 | D_plus | 99 | 0.977 [0.969, 0.985] | 0.818 [0.747, 0.899] | 0.047 |
| 1.000 | A8_lam100 | D | 74 | 0.983 [0.975, 0.990] | 0.946 [0.892, 0.986] | 0.058 |
| 1.000 | A8_lam100 | D_plus | 74 | 0.978 [0.969, 0.985] | 0.811 [0.716, 0.905] | 0.047 |
| 1.000 | A8norm_w0.5 | D | 548 | 0.993 [0.990, 0.996] | 0.991 [0.982, 0.998] | 0.058 |
| 1.000 | A8norm_w0.5 | D_plus | 548 | 0.996 [0.994, 0.998] | 0.982 [0.969, 0.993] | 0.047 |
| 1.000 | A6_lam1 | D | 144 | 0.968 [0.959, 0.977] | 0.715 [0.646, 0.785] | 0.058 |
| 1.000 | A6_lam1 | D_plus | 144 | 0.986 [0.979, 0.991] | 0.986 [0.965, 1.000] | 0.047 |
| 1.000 | A6_lam100 | D | 111 | 0.966 [0.955, 0.975] | 0.658 [0.568, 0.739] | 0.058 |
| 1.000 | A6_lam100 | D_plus | 111 | 0.986 [0.979, 0.992] | 0.982 [0.955, 1.000] | 0.047 |

**Paired D_plus minus D (same rows, paired bootstrap)**

| eps | attack | n_pos | TPR D_plus - D [95% CI] | AUROC D_plus - D [95% CI] |
|---|---|---|---|---|
| 1.000 | A1 | 656 | 0.000 [0.000, 0.000] | 0.005 [0.002, 0.008] |
| 1.000 | A6norm_w0.5 | 493 | 0.091 [0.067, 0.118] | 0.008 [0.005, 0.011] |
| 1.000 | A8_lam1 | 99 | -0.051 [-0.121, 0.010] | 0.000 [-0.006, 0.006] |
| 1.000 | A8_lam100 | 74 | -0.135 [-0.216, -0.068] | -0.005 [-0.012, 0.000] |
| 1.000 | A8norm_w0.5 | 548 | -0.009 [-0.018, -0.002] | 0.003 [0.001, 0.006] |
| 1.000 | A6_lam1 | 144 | 0.271 [0.194, 0.347] | 0.017 [0.010, 0.025] |
| 1.000 | A6_lam100 | 111 | 0.324 [0.234, 0.414] | 0.020 [0.011, 0.029] |

**PRIMARY: equal attacker effort, oracle union per defender** (D attacked by A1 + A6 x 3, D_plus by A1 + A8 x 3; a source row counts as evaded if ANY candidate aimed at that defender flips it to benign and stays below that defender's threshold; attacker with query access; paired bootstrap over source rows within seed)

| eps | seeds | n_source_rows | union_flipped_D_candidates | union_flipped_Dplus_candidates | succ_undet_union_D | succ_undet_union_Dplus | D_plus - D [95% CI] |
|---|---|---|---|---|---|---|---|
| 1.000 | seed 8 | 985 | 0.708 | 0.728 | 0.059 | 0.036 | -0.023 [-0.037, -0.009] |

**Secondary: union of all 7 candidates under each detector.** This comparison is ASYMMETRIC: the A6 candidates are aimed at D and the A8 candidates at D_plus, so each detector also faces candidates that were not optimised against it.

| eps | seeds | candidates | n_source_rows | union_flipped | succ_undet_union_D | succ_undet_union_Dplus | D_plus - D [95% CI] |
|---|---|---|---|---|---|---|---|
| 1.000 | seed 8 | A1 + A6 x 3 + A8 x 3 (both detectors face all 7) | 985 | 0.753 | 0.060 | 0.037 | -0.023 [-0.038, -0.010] |

**Per source class: equal-effort union** (n = rows per seed)

| eps | class | n | union_flipped_A1_A6 | union_flipped_A1_A8 | union_undet_D | union_undet_Dplus | flag |
|---|---|---|---|---|---|---|---|
| 1.000 | bot | 150.000 | 0.993 | 0.993 | 0.000 | 0.000 |  |
| 1.000 | ddos | 150.000 | 0.880 | 0.847 | 0.380 | 0.220 |  |
| 1.000 | dos_goldeneye | 150.000 | 0.660 | 0.760 | 0.000 | 0.000 |  |
| 1.000 | dos_hulk | 150.000 | 0.640 | 0.680 | 0.000 | 0.000 |  |
| 1.000 | dos_slowloris | 150.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| 1.000 | ssh_patator | 150.000 | 0.933 | 0.947 | 0.000 | 0.000 |  |
| 1.000 | webattack | 85.000 | 0.953 | 0.976 | 0.012 | 0.024 | n < 100 |

**Per source class: A1, A6 lambda 1, A8 lambda 1** (n_per_seed = rows per seed)

| eps | attack | class | n_rows | n_per_seed | success | succ_undet_D | succ_undet_Dplus | tpr_D | tpr_Dplus | seed_range_succ_undet_D | seed_range_succ_undet_Dplus | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.000 | A1 | bot | 150 | 150 | 0.993 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | ddos | 150 | 150 | 0.807 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_goldeneye | 150 | 150 | 0.627 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_hulk | 150 | 150 | 0.487 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | dos_slowloris | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A1 | ssh_patator | 150 | 150 | 0.920 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A1 | webattack | 85 | 85 | 0.953 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | n < 100 |
| 1.000 | A6_lam1 | bot | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | ddos | 150 | 150 | 0.487 | 0.267 | 0.000 | 0.452 | 1.000 | 0.267 | 0.000 |  |
| 1.000 | A6_lam1 | dos_goldeneye | 150 | 150 | 0.053 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | dos_hulk | 150 | 150 | 0.040 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | dos_slowloris | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | ssh_patator | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A6_lam1 | webattack | 85 | 85 | 0.671 | 0.012 | 0.024 | 0.982 | 0.965 | 0.012 | 0.024 | n < 100 |
| 1.000 | A8_lam1 | bot | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | ddos | 150 | 150 | 0.233 | 0.087 | 0.107 | 0.629 | 0.543 | 0.087 | 0.107 |  |
| 1.000 | A8_lam1 | dos_goldeneye | 150 | 150 | 0.007 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | dos_hulk | 150 | 150 | 0.080 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | dos_slowloris | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | ssh_patator | 150 | 150 | 0.000 | 0.000 | 0.000 |  |  | 0.000 | 0.000 |  |
| 1.000 | A8_lam1 | webattack | 85 | 85 | 0.600 | 0.000 | 0.024 | 1.000 | 0.961 | 0.000 | 0.024 | n < 100 |
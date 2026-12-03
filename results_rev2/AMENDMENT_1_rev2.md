# AMENDMENT_1_rev2: second random draw, 2018 DoS Slowloris

Recorded 2026-12-01 00:13 Amman time (UTC+3), from Windows Get-Date, in Task 56.

## Status of the decisions file

results_rev2\DECISIONS_rev2.md is unchanged. Its md5 was verified immediately before this amendment was written:
9cae6f49972a81a7c9acc9bb0ca95ebb (the value recorded in Task 55). It stays read-only.

## Amendment

Decision 5 (second random draw of source rows: ranks 150 to 299 of the saved random order, both datasets, seeds 0 to
2) is amended for one class on one dataset:

- 2018, DoS Slowloris: the second draw takes the next 150 non-flagged rows after the first draw in the saved random
  order (rank_in_class order of results\stage7\stage7c\raw\selection.parquet; near-duplicate rows excluded, rows of the
  first draw excluded). Up to 116 rows are available.
- Every other class on 2018, and every class on 2017, keeps ranks 150 to 299 (with the two 2018 exclusions of the
  2018 source-row rule, which do not remove any row of those classes).

Reason: on 2018, ranks 150 to 299 give only 16 usable DoS Slowloris rows, because the first 2018 draw already took
the first 150 non-flagged Slowloris rows, whose ranks reach 278 (handoff\52_rev2_prep.md, sections 4d and 10).

## Provenance

The amendment was proposed by the author's assistant (Claude, in Task 55 and Task 56) on 2026-12-01, before the
second draw started. When this file was written, no second-draw run had started and no second-draw result (no attack
row, no union, no comparison) existed: results_rev2\stage9 contained only the empty folder ablation.

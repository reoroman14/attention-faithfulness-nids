# AMENDMENT_2_rev2: control b subset, memory gate restarted at chunk 25 after the pre-registered cache release

Recorded 2026-12-02 20:43 Amman time (UTC+3), from Windows Get-Date (time zone Jordan Standard Time), in Task 57.

## Status of the decisions file and of Amendment 1

results_rev2\DECISIONS_rev2.md is unchanged: md5 9cae6f49972a81a7c9acc9bb0ca95ebb, verified immediately before this
amendment was written. results_rev2\AMENDMENT_1_rev2.md is unchanged: md5 7825190685c1b896a24f33454ce57a2e. Both stay
read-only.

## What happened

Decision 6 (control b adaptive subset: chunk 25 with the existing shared-memory gate; fallback chunk 10, then the exact
chunked gradient). The full-size memory pilot (bpilot: 2017, seed 0, 350 rows, 5 PGD steps, then the true-feature
scoring) failed on 2 Dec 2026:

- chunk 25 (16:09): shared max 1.01 GB (limit 0.5), torch max reserved 8.10 GB (limit 6.5);
- chunk 10 (16:09 to 16:12, 3 attempts): shared max 0.45 GB, torch max reserved 7.54 GB (limit 6.5).

The runner stopped (results_rev2\STOPPED_20261202_1612.txt). No control b attack started.

## Diagnosis (Task 57, read-only; evidence in handoff\54_bsubset_fix.md)

- No other or leftover process held GPU memory (nvidia-smi and the Windows GPU counters: about 0.42 GB dedicated used
  by the desktop, no compute process, no python.exe).
- "reserved" is torch.cuda.max_memory_reserved() of the pilot process itself, and "shared" is the Windows counter
  GPU Process Memory(pid_<own pid>)\Shared Usage. Both measure the pilot process only.
- The peak is not in the attack (max reserved 3.54 GB at chunk 25, 1.51 GB at chunk 10) but in the true-feature
  scoring that follows it (vectors, then vectors_b, on all 350 rows), where the peak allocated memory is only 3.63 GB.
  The PyTorch caching allocator keeps the blocks cached by the attack and by vectors, and adds new segments for
  vectors_b; reserved memory grows to 8.1 GB on an 8 GB card that has about 7.5 GB free, and the excess goes into
  shared system memory (a real spill: in a read-only repeat, shared 0.95 GB and the scoring took 6.1 s instead of
  2.6 s). The memory gate therefore measured a real problem; it is not weakened.
- The pre-registered memory step of the plan (handoff\51_review2_plan.md, section 3.d, item 2: "chunk 25 with
  torch.cuda.empty_cache() between chunks and before scoring. Then the existing full-size pilot gate") was not
  implemented in src_rev2 (E11). The two failed pilots ran without it.
- Read-only repeat with the cache released after every attack chunk, before the scoring and between vectors and
  vectors_b: torch max reserved 5.02 GB (2017) and 5.01 GB (2018), shared max 0.076 GB (the idle level of the process),
  scoring 2.6 s; the attacked inputs and the occlusion and GradientSHAP vectors were bit-identical to the run without
  the cache release (md5 of the arrays).

## Amendment

1. src_rev2\stage9b_dplus_adaptive.py releases the CUDA cache (torch.cuda.empty_cache()) before and after every attack
   chunk, before the true-feature scoring, and between vectors and vectors_b, in both bpilot and attack (CHANGES entry
   E17). This implements the pre-registered memory step; it does not change any computed value.
2. The memory gate of decision 6 is restarted once from its first step, chunk 25, with this code. The earlier failed
   pilot records are kept under dated names (results_rev2\stage9\adaptive_bsubset\2017\
   bpilot_chunk25_20261202_1609_failed.csv, bpilot_chunk10_20261202_1612_failed.csv,
   results_rev2\steps\bsubset_chunk25_pilotfailed_20261202_1609.txt, results_rev2\STOPPED_20261202_1612.txt) and are
   reported.
3. Unchanged: the limits (shared GPU memory below 0.5 GB and torch max reserved below 6.5 GB in the full-size pilot;
   the watchdog stops the process at a shared value above 1.0 GB for 3 polls), the chunk sizes (25, then 10), the
   fallback order (chunk 25, then chunk 10, then the exact chunked gradient), the subset, seeds, settings, attacker and
   every other part of decision 6. The measured quantities are unchanged (option "measure a different quantity" was
   not used).
4. If the restarted chunk-25 gate fails, the runner goes to chunk 10 with the same limits, as pre-registered; if that
   fails, the next step is the exact chunked gradient, as pre-registered.

## Provenance

Proposed by the author's assistant (Claude, Task 57) on 2026-12-02, after the memory pilots failed and before any
control b result existed. When this file was written, results_rev2\stage9\adaptive_bsubset held only the pilot memory
records (2017\bpilot_chunk25.csv, 2017\bpilot_chunk10.csv: memory and timing values only), log_bpilot.txt and
memlog.csv. No control b attack row, score, threshold comparison, union or summary of the subset existed, and the pilot
neither saved nor logged any score. The decision depends only on memory measurements.

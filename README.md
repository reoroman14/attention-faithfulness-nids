# Attention explanations and consistency monitoring in transformer intrusion detection under protocol-constrained adaptive attacks

Code, configuration files, summary result files and the generators of every table, figure and number of the paper
"Attention explanations and consistency monitoring in transformer intrusion detection under protocol-constrained
adaptive attacks" (submitted to Scientific Reports; revision 2, December 2026).

**What the project is.** A feature-tokenizer transformer (FT-Transformer) is trained to classify network flows of
two corrected intrusion datasets, LYCOS-IDS2017 and LycoS-Unicas-IDS2018. The project measures:
- whether attention is a faithful explanation of these flow classifiers, on clean flows and under protocol-constrained
  attacks (training seeds 0 to 2);
- whether attention-attribution consistency scores improve a confidence-and-distance attack detector. The detector is
  evaluated against an attacker that is adaptive to the base detector D but unaware of the consistency scores (A6),
  one that models the scores through differentiable stand-ins (A8), and one that optimises the exact score of the
  extended detector D+ (A8x). A6x gives the attacker of the base detector the iterate selection of A8x. Control
  detectors separate the role of attention. In revision 2 the detectors D and D+ and their attackers were run on
  10 training seeds (0 to 9).

**Access.** The repository is publicly available, with tagged releases: `submitted-scientific-reports-2026-10` (first
submission) and `submitted-scientific-reports-2026-12-rev2` (revision 2, this version).

## Folder layout

| Entry | Content |
|---|---|
| `src/` | The pipeline, stages 1 to 9 (data, models, explanations, constraints and attacks, detectors, the 2018 dataset, near-duplicate analysis, controls for D+, Stage B adaptive attacks on the controls, A8x and A6x), the FT-Transformer model (`src/models/`) and the configuration (`src/config.py`) |
| `results/` | Summary result files only: CSV tables (means, intervals, counts and rates per seed, class, method, attack or budget), small metadata files, run logs and the two run configurations read by stage 9 (`results/runs/*/config.json`). `results/stage9/` holds the summaries of the controls for D+ (`ablation/`), of Stage B (`adaptive/`), of A8x (`a8x/`) and of A6x (`a6x/`) |
| `src_rev2/` | Revision 2: copies of the `src/` modules used for the added seeds, the second draw of source rows and the control b subset, the final CPU analyses (`cpu_final_rev2.py`, `cpu_final_ext_rev2.py`), the run scripts (`run_rev2.ps1`, `run_all_rev2.ps1`, `launch_rev2.ps1`) and `print_headline_rev2.py` (see "Revision 2"). `src/` is unchanged |
| `results_rev2/` | Revision 2: the decisions file and its two amendments, the record of every code change (`CHANGES_src_rev2.md`), the final analysis tables (`cpu/final/`), the summary files, run logs and run configurations of the added runs, and the md5 of the frozen files (`FROZEN_MD5.txt`) |
| `paper/` | Generators of the earlier version of the paper (numbers, tables, figures), imported by the newer generators, and their generated outputs (`paper/generated/`) |
| `paper_v3/` | Restructured manuscript: sources (`main.tex`, `sections/`, `references.bib`), generators (`gen/`) and generated tables, figures and number macros (`generated/`) |
| `paper_srep/` | Scientific Reports version, first submission: sources (`main.tex`, `supplementary.tex`, `decisions.tex`, `sections/`, `si/`, `references.bib`), generators (`gen/`) and generated outputs (`generated/`) |
| `paper_srep_rev1/` | Revision 1: sources and generated outputs (`generated/`), read by the revision-2 generators for the tables that revision 2 keeps |
| `paper_srep_rev2/` | Revision 2: sources, generators (`gen/`) and generated outputs (`generated/`) |
| `decisions/` | The decision records of the first submission with the outcome rules recorded before the runs (see below) |
| `requirements.txt`, `LICENSE`, `.gitignore` | Environment, licence (MIT) and ignore rules |

## Environment

- Python 3.14.
- The packages and versions are in `requirements.txt`.
- torch 2.11.0, CUDA 12.8 build:
  `pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128`
- The reported runs used one Windows PC with one GPU with 8 GB of memory and 32 GB of RAM.
- Revision 2: every run configuration (`results_rev2/runs/*/config.json`, 49 runs) records the same environment:
  Python 3.14.8, Windows 11 (10.0.26300), NVIDIA GeForce RTX 4060 Laptop GPU, torch 2.11.0+cu128, numpy 2.5.3,
  pandas 3.0.6, pyarrow 25.0.1, scikit-learn 1.9.1, scipy 1.18.1, captum 0.9.0, shap 0.52.0 and xgboost 3.4.1.
  `results_rev2/cpu/final/RUN_META.json` and `F_RUN_META.json` record the number of bootstrap replicates (10,000),
  the run times and the files written; they do not record package versions.

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## Revision 2 (Scientific Reports major revision, December 2026)

**What revision 2 added:**
- Training seeds 3 to 9 (10 in total with seeds 0 to 2) for the FT-Transformer on both datasets, the detectors D and
  D+, the evasion attack A1 and the three settings of each of A6, A8, A8x and A6x.
- An interval across training seeds for the headline difference D+ minus D: a two-way crossed percentile bootstrap
  over seeds and source rows (10,000 replicates, the same row draw for every drawn seed), the seed-level t interval
  and the counts of seeds above, below and equal to zero; the interval with the seeds fixed is reported separately as
  conditional on the trained seeds.
- A second random draw of source rows (seeds 0 to 2), an adaptive attack on the attribution-only control b on a
  class-balanced subset of the source rows (seeds 0 to 2) and the false-positive-rate targets 1% and 10%.

**Seeds.** Seeds 0 to 2 are the seeds of the first submission. Seeds 3 to 9 were trained in revision 2 and run in the
fixed order 3, 4, 5, 6, 7, 8, 9 recorded in `results_rev2/DECISIONS_rev2.md`. The explanation analyses, the
constrained attacks, the adaptive controls, the per-class results, the near-duplicate analysis, the second draw and the
control b subset use seeds 0 to 2 only.

**Reproducing the headline table from the included files.** From the repository root:

```
.venv\Scripts\python.exe src_rev2\print_headline_rev2.py
```

It needs numpy, pandas and scipy only. It prints the headline rows of `results_rev2/cpu/final/A_headline.csv`, and it
recomputes from the per-seed values in `A_per_seed.csv` the mean over seeds, the seed standard deviation, the seed-level
t interval and the seed counts, which it checks against `A_headline.csv` (exit code 1 on a mismatch). The crossed
bootstrap and conditional intervals are read from `A_headline.csv`: recomputing them needs the per-row attack files,
which are not included (`src_rev2/cpu_final_rev2.py` computes them from those files). Output on the included files:

```
Revision 2 headline, V1, primary row rule, epsilon = 1 (source: results_rev2/cpu/final)
Dataset  Comparison                                            D     D+     Mean       Crossed 95%        Seed t 95%   +/-/0   Conditional 95%
2017     D+ (A1 + A8x x3) minus D (A1 + A6 x3)             0.221  0.272   +0.051  [-0.011, +0.117]  [-0.026, +0.127]   5/5/0  [+0.039, +0.062]
2017     D+ (A1 + A8 x3) minus D (A1 + A6 x3), stand-in    0.221  0.204   -0.017  [-0.079, +0.049]  [-0.094, +0.059]   4/6/0  [-0.028, -0.007]
2017     D+ (A1 + A8x x3) minus D (A1 + A6x x3)            0.221  0.272   +0.051  [-0.013, +0.117]  [-0.026, +0.127]   5/5/0  [+0.039, +0.062]
2018     D+ (A1 + A8x x3) minus D (A1 + A6 x3)             0.051  0.050  -0.0005  [-0.023, +0.020]  [-0.025, +0.024]   7/3/0  [-0.004, +0.003]
2018     D+ (A1 + A8 x3) minus D (A1 + A6 x3), stand-in    0.051  0.038   -0.013  [-0.035, +0.007]  [-0.037, +0.011]   5/5/0  [-0.018, -0.009]
2018     D+ (A1 + A8x x3) minus D (A1 + A6x x3)            0.051  0.050  -0.0005  [-0.022, +0.020]  [-0.025, +0.024]   7/3/0  [-0.004, +0.003]
Per-seed headline differences (seeds 0 to 9):
  2017: +0.114 / -0.037 / +0.149 / -0.001 / +0.147 / -0.028 / -0.063 / +0.228 / -0.083 / +0.080
  2018: -0.050 / +0.040 / +0.039 / +0.038 / +0.001 / +0.009 / +0.001 / -0.056 / -0.029 / +0.002
Recomputed values that differ from A_headline.csv: 0
```

A positive difference means that D+ left more source rows successful and undetected than D. Across the 10 seeds the
difference is not established on either dataset.

**Regenerating the revision-2 numbers, tables and figures** (`paper_srep_rev2/generated/`), from the repository root:

```
.venv\Scripts\python.exe paper_srep_rev2\gen\make_numbers_rev2.py    # numbers_rev2.tex, numbers_rev2_index.json/.md, srep_numbers.tex
.venv\Scripts\python.exe paper_srep_rev2\gen\make_tables_rev2.py     # new and rebuilt tables
.venv\Scripts\python.exe paper_srep_rev2\gen\make_figures_rev2.py    # Figures 1 and 2
.venv\Scripts\python.exe paper_srep_rev2\gen\build_srep_rev2.py      # flat main.tex and supplementary.tex
.venv\Scripts\python.exe paper_srep_rev2\gen\checks_rev2.py          # journal limits and consistency checks
```

- **What regenerates from this repository alone.** The first three scripts were run on a copy of this repository,
  without the per-row files. Every file they wrote was identical to the included version (apart from the date lines
  and the PDF creation dates), except:
  - `\rvBsubRuns` and `\rvBsubRowsAll` (`numbers_rev2.tex`) and the control b run row of `si_t_runs.tex`: they count
    the per-row files `results_rev2/stage9/adaptive_bsubset/*/seed*/rows_B_b_*.parquet`, which are not included, so a
    regeneration writes 0 instead of 18 runs and 6,300 rows;
  - `main_t_union_adaptive.tex` (Table 5): the included file has one line added by hand,
    `\renewcommand{\arraystretch}{0.85}`, so that the table fits on its page in the submitted manuscript;
    `make_tables_rev2.py` does not write it.
- **Fixed local folders.** `build_srep_rev2.py` writes the flat submission files to `C:\attn_submission_srep_rev2`
  and `C:\attn_submission_srep_si_rev2`, and `checks_rev2.py` reads those folders and the revision-1 submission
  (`C:\attn_submission_srep_rev1`, `C:\attn_submission_srep_si_rev1`), which are not in this repository. Change the
  paths at the top of these scripts on another machine. The submitted revision-2 manuscript was built this way, with
  the Table 5 line above added.
- **Release tag.** `paper_srep_rev2/decisions.tex` sets `\releaseTag` to `submitted-scientific-reports-2026-12-rev2`,
  the tag of this version.
- **Title page.** In the repository copies of `paper_srep_rev1/main.tex` and `paper_srep_rev2/main.tex` the e-mail
  addresses of the title page are removed; the submitted manuscripts have them.

**Rerunning the revision-2 runs.** They need the datasets, the per-row files and the model checkpoints of seeds 0 to 2
produced by the pipeline below, and a GPU. Importing any `src_rev2` module installs a path overlay and a write guard
(`src_rev2/rev2paths.py`): every write goes to `results_rev2/`, reads fall back to `results/` only for seeds 0 to 2
and a fixed list of seed-independent inputs, and any write outside `results_rev2/` raises an error.
`results_rev2/CHANGES_src_rev2.md` lists every change of `src_rev2/` against `src/` (entries E0 to E19) with the full
diffs.
- **Order:** `src_rev2/run_rev2.ps1` runs one step (`-Step check`, `-Step seed -Seed 3` to `9`, `-Step draw2`,
  `-Step bsubset -Chunk 25`). `src_rev2/run_all_rev2.ps1` runs all steps in the fixed order, refuses to start unless
  `results_rev2/DECISIONS_rev2.md` has the recorded md5, and stops at the calendar cut-off of the decisions file.
  `src_rev2/launch_rev2.ps1` starts it detached. All three use the fixed project folder `C:\attn_faithfulness_nids`.
- **Final CPU analyses** (on the per-row files, CPU only): after `set CUDA_VISIBLE_DEVICES=` (empty; the scripts
  stop otherwise), `python -B -m src_rev2.cpu_final_rev2 --boot 10000` and
  `python -B -m src_rev2.cpu_final_ext_rev2 --boot 10000`. They write the tables of `results_rev2/cpu/final/`.
- **Run record:** `results_rev2/run_times.csv` (start, end and exit code of every command), `results_rev2/run_all.log`,
  `results_rev2/run_log.csv`, `results_rev2/launches.csv`, `results_rev2/STATUS.txt` and `results_rev2/steps/`.

**Decision records of revision 2** (recorded before the runs they concern; `results_rev2/FROZEN_MD5.txt` gives the md5
of each, equal to the value recorded when it was frozen):

| Record | Content |
|---|---|
| `results_rev2/DECISIONS_rev2.md` | The design, recorded before any new model was trained: the added seeds and their order with the calendar cut-off, the source-row rule for new seeds, the interval methods, the second draw, the control b subset with its memory gate and fallbacks, the extra FPR targets |
| `results_rev2/AMENDMENT_1_rev2.md` | The 2018 DoS Slowloris rows of the second draw, recorded before the second draw started |
| `results_rev2/AMENDMENT_2_rev2.md` | The control b memory gate, restarted after the release of cached GPU memory was implemented, recorded before any control b result existed |
| `results_rev2/cpu/final/00_ANALYSIS_CHOICES_before_results.md` | Every analysis detail the decisions file left open, fixed before any result was computed |
| `results_rev2/cpu/final/00b_EXTENSION_CHOICES_before_results.md` | The extension of three statements to all seeds, fixed before it was computed |

Code comments in `src_rev2/` refer to planning reports under `handoff/`, which are not in this repository; the
decisions they fixed are in the records above.

**Known limitations of the revision-2 files:**
- **One GPU model.** All runs used one NVIDIA GeForce RTX 4060 Laptop GPU (8 GB). Results on other hardware or
  software versions may differ in the last digits; they were not checked.
- **Failed pilots are kept.** The memory gate of the control b subset failed twice before the second amendment: at a
  chunk of 25 rows and at a chunk of 10 rows (3 attempts). The records are kept and are not part of any result:
  `results_rev2/stage9/adaptive_bsubset/2017/bpilot_chunk25_20261202_1609_failed.csv`,
  `results_rev2/stage9/adaptive_bsubset/2017/bpilot_chunk10_20261202_1612_failed.csv`,
  `results_rev2/steps/bsubset_chunk25_pilotfailed_20261202_1609.txt` and `results_rev2/STOPPED_20261202_1612.txt`.
- **Seeds 0 to 2 only** for the analyses listed under "Seeds", including the control b subset, which was attacked
  with a stand-in attacker on 50 source rows per class.
- **Per-row files and checkpoints** of revision 2 are not included (see "Not included, and why"), so the crossed
  bootstrap and conditional intervals and the b-subset run counts cannot be recomputed from this repository alone.

## Regenerating tables, figures and numbers

Every number in the paper is a LaTeX macro, written by a generator from the result files. Each macro line in
`numbers.tex` is preceded by a comment that names its source file. Run the commands from the repository root. The
revision-2 generators are described in "Revision 2" above.

**Scientific Reports version** (`paper_srep/generated/`). The `paper_srep` generators import the `paper_v3` generators, which import those in `paper/`; each writes only into its own `generated/` folder.

```
.venv\Scripts\python.exe paper_srep\gen\make_numbers_srep.py    # numbers.tex, numbers_index.json, srep_numbers.tex
.venv\Scripts\python.exe paper_srep\gen\make_tables_srep.py     # every table (main_t_*.tex, si_t_*.tex)
.venv\Scripts\python.exe paper_srep\gen\make_figures_srep.py    # every figure (f_*.pdf)
.venv\Scripts\python.exe paper_srep\gen\make_bib_srep.py        # paper_srep\references.bib (see the note below)
.venv\Scripts\python.exe paper_srep\gen\build_srep.py           # flat main.tex and supplementary.tex
.venv\Scripts\python.exe paper_srep\gen\checks_srep.py          # journal limits and consistency checks
```

**Restructured version** (`paper_v3/generated/`):

```
.venv\Scripts\python.exe paper_v3\gen\make_numbers_v3.py
.venv\Scripts\python.exe paper_v3\gen\make_tables_v3.py
.venv\Scripts\python.exe paper_v3\gen\make_figures_v3.py
.venv\Scripts\python.exe paper_v3\gen\build.py
.venv\Scripts\python.exe paper_v3\gen\checks_v3.py
```

**Earlier version** (`paper/generated/`):

```
.venv\Scripts\python.exe paper\make_numbers_tex.py
.venv\Scripts\python.exe paper\make_tables_v2.py
.venv\Scripts\python.exe paper\make_figures_v2.py
```

**Notes on the generators:**
- **Build and check scripts write or read fixed local folders.** `build_srep.py` writes the flat submission files to
  `C:\attn_submission_srep` and `C:\attn_submission_srep_si`, and `build.py` writes to `C:\attn_submission_v3`; both
  refuse to write into folders that hold other files. The check scripts read those folders (`checks_v3.py` also reads
  the earlier submission `C:\attn_submission_cyse\main.tex`). Change the paths at the top of these scripts on
  another machine.
- **`make_bib_srep.py` reads a local file.** It takes the repository address from the named copy of the earlier
  submission, `C:\attn_submission\delete\main.tex`, which is not in this repository. The `paper_srep/references.bib`
  it wrote is included.
- **Font workaround.** On the machine used for the paper, an application-control policy blocked the compiled fontTools
  modules that matplotlib's PDF backend imports. `paper_v3/gen/common.py` therefore loads the pure-Python fontTools
  sources inside its own process. `paper/make_figures_v2.py` run on its own may fail on such a machine and works
  elsewhere.
- **Title page.** In this repository copy of `paper_srep/main.tex` the e-mail addresses of the title page are
  removed; the submitted manuscript has them.

### What can be regenerated from this repository alone

Each generator function was run on a copy of this folder, without the per-row files.

**Runs from the summary files** (42 of 55 functions):
- Numbers: the old macro groups params, neardup, clean, attacks, defenders, flip_split, appendix, audit,
  randomisation and ablation; the A8x union, TPR and extra macros (`union_a8x`, `tpr_a8x`, `extra_a8x`); and the A6x
  outcome phrase (`srep_extra`).
- Tables:
  - from `paper/make_tables_v2.py`: t1 to t6, t10, t12, t14 and t15;
  - from paper_v3: t_data, t_clean, t_attn_attack, t_flip, t_attacks, t_union_adaptive, t_neardup_compact,
    t_union_a8, t_a8x_setting, t_a8x_tpr, t_runs, t_standin and t_impl;
  - from paper_srep: the merged table t_attn_flip.
  - Each of these regenerated tables is identical to the included version, apart from the date line, except
    t_constraints (see below).
- Figures: the pipeline figure, the headline figure (f_headline), the mass-ratio figure and the evasion-by-budget
  figure.

**Needs per-row files that are not included** (13 functions). The included generated files are the versions used in
the paper.

| Generator function | Missing input |
|---|---|
| numbers `datasets` | `results/stage6/final/seed0/negatives.pkl` |
| numbers `review` | `results/stage3/selection.parquet` |
| numbers `stage_b`, `a8x_runs`, `a6x` | the per-row attack files `rows_*.parquet` of `results/stage9/adaptive`, `a8x` and `a6x` (row counts, validity, run times) |
| tables t7, t8, t9, t11, t13 of `paper/make_tables_v2.py` | per-row `rows_*.parquet` / `*.npz` of stages 5 to 8 |
| table t_per_class_v1 | `results/stage3/selection.parquet` |
| figures f4 (detection TPR) and f5 (per-class heatmap) of `paper/make_figures_v2.py` | per-row files of stages 6 and 7 |

- **Whole scripts stop.** Because of these functions, `make_numbers_tex.py`, `make_numbers_v3.py`,
  `make_numbers_srep.py` and the table and figure scripts stop with an error when run as a whole without the per-row
  files.
- **t_constraints.** Its validity count is computed from per-row files, so a regeneration without them writes
  "0 of 0". The included `t_constraints.tex` is correct.
- **Full regeneration** of every file needs the per-row files, which are produced by rerunning the pipeline below on
  the datasets.

## Rerunning the pipeline

The pipeline needs the datasets (see below) under `data/`, as described in `src/config.py` and
`src/stage7a_inspect_2018.py`:
- `data/pcap_lycos/<Day>-WorkingHours.pcap_lycos.csv`;
- `data/labelling.py` and `data/python_logs/labelling_info.log`, from the LYCOS-IDS2017 distribution;
- `data/lycos-unicas-ids2018/LycoS-Unicas-IDS2018.csv`.

Each stage writes to `results/`.

**LYCOS-IDS2017:**

```
python src/run_labelling.py
python src/stage1_data.py
python src/stage2_train.py
python src/stage3_explain.py
python src/stage3c_diagnostics.py
python src/stage4_constraints.py
python src/stage4c_static_control.py
python src/stage5_fullrun.py
python src/stage6d_final.py
python src/stage6e_strong.py
python src/stage6e_strong.py --set stage6e.seeds_e=[1] --set stage6e.chunk_candidates=[100,50] --set stage6e.out_dir_e=results/stage6/strong_s8c_staging --set stage6e.progress_log_e=false
```

The last command runs A8 for seed 1. Copy `results/stage6/strong_s8c_staging/seed1/` into `results/stage6/strong/`,
then check it with:
- `python src/stage8c_verify_a8_seed1.py`;
- `python src/stage8c_compare.py`.

**LycoS-Unicas-IDS2018:**

```
python src/stage7a_inspect_2018.py
python src/stage7b_prepare_train_2018.py
python src/stage7c_explain_2018.py
python src/stage7d_attack_2018.py
python src/stage7e_defense_2018.py
```

**Both datasets, near-duplicate analysis** (CPU, on the saved per-row results):

```
python src/stage8_neardup.py
python src/stage8_sensitivity.py
python src/stage8b_clean_v1.py
python src/stage8d_flip_split.py
```

**Stage 9, both datasets** (run as modules from the repository root; the attack phases use the GPU):

```
python -m src.stage9_dplus_ablation gate0
python -m src.stage9_dplus_ablation stageA
python -m src.stage9_dplus_ablation summary
python -m src.stage9b_dplus_adaptive gate0b
python -m src.stage9b_dplus_adaptive standin_quality
python -m src.stage9b_dplus_adaptive pilot
python -m src.stage9b_dplus_adaptive attack
python -m src.stage9b_dplus_adaptive summary
python -m src.stage9c_a8x sanity
python -m src.stage9c_a8x pilot
python -m src.stage9c_a8x attack
python -m src.stage9c_a8x summary
python -m src.stage9d_a6x extra
python -m src.stage9d_a6x sanity
python -m src.stage9d_a6x pilot
python -m src.stage9d_a6x attack
python -m src.stage9d_a6x summary
```

- **Stage 9 scripts:**
  - `src/stage9_dplus_ablation.py`: the controls for D+;
  - `src/stage9b_dplus_adaptive.py`: Stage B, the adaptive attackers of the controls;
  - `src/stage9c_a8x.py`: A8x;
  - `src/stage9d_a6x.py`: A6x.
- **Options and phases:** `--years` and `--max-hours` are optional. Each phase is described in the comment at the top
  of its script.
- **Gates:**
  - `gate0` reproduces the published detectors from `results/runs/20261005-170553_stage6d_final/config.json` (2017)
    and `results/runs/20261006-144518_stage7e_defense_2018/config.json` (2018).
  - The sanity phases of A8x and A6x stop on any failure.
- **Decision records:** code comments refer to them under `handoff/`. In this repository they are in `decisions/`.

**Pilot and superseded scripts**, kept for provenance and not part of the final pipeline:
- `src/stage4_attack.py` (stage 4 pilot);
- `src/stage4b_followup.py`;
- `src/stage6_defense.py`, `src/stage6b_defense.py` and `src/stage6c_defense.py`;
- `src/check_stage2.py`, `src/smoke_test.py` and `src/fix_xgb_checkpoint.py`;
- `paper/make_figures.py`, an earlier version that is still imported for its style settings.

`src/stage4_attack.py`, `src/stage4_constraints.py` and `src/stage4c_static_control.py` are also imported by later
stages.

## Decision records and outcome rules

The attackers A8x and A6x and the adaptive attacks on the control detectors (Stage B) were designed after the earlier
results were known. Their outcome rules and amendments were recorded before the runs, before any attack row of the
attacker concerned existed:

| Record | Content |
|---|---|
| `decisions/33_decisions.md` | Stage B: the controls attacked, their attackers, the headline quantity and the rule for the comparisons (control minus D, control minus D+), and the recorded deviation for control b, which was not attacked adaptively in the first submission (revision 2 attacked it on a subset, see "Revision 2") |
| `decisions/36_decisions_A8x.md` | A8x: design, the outcome rule (the 95% interval of D+ minus D on 2017, row set V1, as the deciding quantity; an interval containing 0 or lying above 0 means that the gain of D+ measured with A8 did not hold) and Amendment 1 (sanity-check tolerance and the 1e-3 selection margin) |
| `decisions/38_decisions_A6x.md` | A6x: design, the outcome rule (an interval above 0 means that the comparison does not depend on the selection rule) and the amendment on the chunk size |

The run records (`results/stage9/a8x/log_sanity*.txt`, `results/stage9/a6x/log_sanity*.txt` and the pilot and attack
logs) show the order of sanity checks, pilots and attacks. The decision records of revision 2 are listed under
"Revision 2".

## Not included, and why

- **Raw datasets and per-flow rows.** They are not redistributed. Obtain the datasets from their original sources and
  cite them as their owners request:
  - LYCOS-IDS2017 (Rosay et al., 2021; 2022): https://lycos-ids.univ-lemans.fr/download-lycos-ids2017.html
  - LycoS-Unicas-IDS2018 (Cantone et al., 2024): https://github.com/MarcoCantone/LycoS-Unicas-IDS2018, with the data
    file at https://drive.google.com/file/d/12dQPcqRDJFeJGmqqshzdYN8M5t5tMXbQ/view?usp=sharing
  - CIC-IDS2017 and CSE-CIC-IDS2018 (Sharafaldin, Habibi Lashkari and Ghorbani, ICISSP 2018,
    doi:10.5220/0006639801080116). CIC-IDS2017: https://www.unb.ca/cic/datasets/ids-2017.html, with the download
    form at http://cicresearch.ca/CICDataset/CIC-IDS-2017/. CSE-CIC-IDS2018 is distributed through AWS Open Data,
    https://registry.opendata.aws/cse-cic-ids2018, as the Amazon S3 bucket `s3://cse-cic-ids2018/` (no AWS account
    required), under terms that require citation and a link to that page.
- **Per-row intermediate files** (`*.parquet`, `*.npz`, `*.npy`, `*.pkl`): attacked rows, per-row explanations and
  scores, selections, negatives and detector inputs. They are not included because of their size: the stage 9 per-row
  files alone take about 0.9 GB, and the full `results/` folder about 3 GB. The per-row and model files of revision 2
  take about 2.1 GB (896 files in `results_rev2/`).
- **Model checkpoints** (`*.pt`, the XGBoost model files), including those of seeds 3 to 9. Too large, and
  reproducible from the pipeline.
- **The built submission folders** (flat `main.tex`, `supplementary.tex` and their figure copies). The build scripts
  produce them from the sources here.
- **Smoke-test and pilot outputs** that the paper does not use, for example `results/stage9/adaptive_smoke/` and the
  self-test folders `results_rev2/_selftest*` of the revision-2 path overlay.
- **Development notes and handoff reports**, except the decision records listed above.

## License

MIT, see `LICENSE`.

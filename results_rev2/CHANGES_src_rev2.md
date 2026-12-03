# CHANGES_src_rev2: every change of src_rev2 against src (Task 55)

Written 2026-12-01, Amman time (UTC+3). Nothing in src\ was changed; src_rev2\ is new. The full unified diff of every
copied module against its original follows the change list (line endings ignored: some originals use LF, the copies
were written with CRLF by Python on Windows; this does not change the code).

## Design

- **Path overlay** (src_rev2\rev2paths.py). Every result path is a RevPath under results_rev2.
  - **Writes** always go to results_rev2.
  - **Reads** use results_rev2 if the file exists there, otherwise results\. The fallback to results\ is allowed only
    for files of the existing seeds 0, 1, 2 and for a whitelist of seed-independent inputs: stage1 data, Stage 2 and
    Stage 7 preprocessing, selection files, 2018 floors and source positions, near-duplicate flags, the two saved run
    configs.
  - Year-level aggregates of the old runs (summaries, gate files, pilots, logs, markers) are never read through the
    overlay, so their existence cannot make a new run skip work.
- **Write guard.** At import, builtins.open, io.open, os.makedirs, mkdir, remove, unlink, rmdir, rename and replace,
  numpy save/savez/savez_compressed, DataFrame.to_parquet/to_csv/to_pickle, Series.to_csv, torch.save and
  xgboost.Booster.save_model are wrapped. Any write outside results_rev2 and the temp folder raises PermissionError.
  This covers C:\attn_faithfulness_nids\results\, src\ and PROGRESS.md.
- **Seed rule** (rev2paths.set_seeds).
  - Every GPU phase that writes per-seed files into the standard folders takes new seeds only (3 to 9).
  - The second draw and the control b subset take seeds 0 to 2 only, and write into their own folders
    (stage9\a8x_draw2_r150_300, stage9\a6x_draw2_r150_300, stage9\adaptive_bsubset).
  - So no revision-2 file can shadow a file of seeds 0 to 2. Seeds are checked before any run folder or GPU work.
  - Default seed lists in the copies are empty: seeds must be given.

## Mechanical changes (src_rev2\_make_copies.py, every copied module)

- **M1.** "from src." becomes "from src_rev2."; "from src import" becomes "from src_rev2 import".
- **M2.** 'ROOT / "results"' becomes 'RESULTS' (the overlay root).
- **M3.** 'ROOT / "PROGRESS.md"' becomes 'RESULTS / "PROGRESS_rev2.md"'. The project PROGRESS.md is never written,
  and the guard refuses it.
- **M4.** A header line, and "from src_rev2.rev2paths import RESULTS, set_seeds" after the first import block. The
  generator inserted "import RESULTS"; ", set_seeds" was added to that line afterwards in all copies (E0).
- **M5.** Default seed lists emptied:
  - '"seeds": [0, 1, 2]' becomes '"seeds": []' (config.py stage2.ftt, stage5, stage6d);
  - '"seeds_e": [0, 2]' becomes '"seeds_e": []' (stage6e);
  - 'SEEDS = [0, 1, 2]' becomes 'SEEDS = []' (stage7b, stage9_dplus_ablation).

Modules copied with the mechanical changes only: config, metrics, models\__init__, models\ft_transformer, preprocess,
stage3_explain, stage4_attack, stage4_constraints, stage6_defense, stage6b_defense, stage6c_defense.

## Manual edits

- **E1 utils.py.** resolve("results/...") returns the overlay path; RESULTS and RUN_INDEX point to results_rev2.
- **E2 stage2_train.py: FT-Transformer of new seeds only.**
  - No XGBoost and no day-confound model.
  - Uses the SAVED results\stage2\preprocess.json (not refitted, not rewritten).
  - Class weights are recomputed and checked against the saved class_weights.json; the file is not rewritten.
  - Seeds come from --set stage2.ftt.seeds=[s] and are checked first.
  - The run folder copies only this run's stage2_*.csv.
- **E3 stage7b_prepare_train_2018.py: training part only.**
  - New --seeds argument.
  - No data preparation, XGBoost, leakage check or PROGRESS entry.
  - Saved 2018 data and preprocessing are read; it stops if they are missing.
  - Writes results_rev2\stage7\seed{s}\ (ftt.pt, curves, per_class, confusion, info) and a small training table.
- **E4 stage5_fullrun.py: A1-only mode (default in revision 2).**
  - Config a1_only = True, a1_eps = [1.0], progress_log False.
  - New function a1_only_seed: constrained A1 exactly as run_seed (run_setting, same generator seed formula); the
    independent checker must accept every row.
  - Writes adv_raw_constrained_A1_eps1.npz (x_adv, pos), and a1only_constrained_A1_eps1.parquet with the clean
    prediction of the seed on every source row (needed for DECISIONS_rev2 item 3).
  - Seeds are checked first.
- **E5 stage4b_followup.py setup.** When results\stage3\attr_seed{s}.npz does not exist (new seeds), the clean top-k
  IG ranking (top, bot, mass0) is left out. It is used only by A2 and A3, not by A1.
- **E6 stage7d_attack_2018.py: A1-only mode for 2018.**
  - seed_setup7 skips the Stage 7c attributions and static vectors when they do not exist.
  - The 2018 budget floors and the source positions are recomputed and must equal the saved files; they are not
    rewritten (CPU-checked in Task 55: floors max abs diff 3.6e-15, 985 positions identical).
  - Then a1_only_seed per seed. Seeds are checked first.
- **E7 stage6d_final.py.**
  - progress_log False; eps [1.0].
  - rev2_skip_A7: A7 is not attacked (not in the revision-2 scope).
  - New seeds only (checked first).
- **E8 stage6e_strong.py.**
  - chunk_candidates [100, 50] (the published seed 1 setting; 250 can spill on Windows).
  - progress_log_e False.
  - OLD rows without A7 (stage6d skips A7).
  - New seeds only.
- **E9 stage7e_defense_2018.py.** eps [1.0]; new seeds only (checked first).
- **E10 stage9_dplus_ablation.py.**
  - EPS_LIST [1.0] overrides the eps of the saved run configs.
  - New --seeds argument, required for gate0 and stageA, new seeds only.
  - Gate, A6-agreement and stageA-defender files are named by the seeds of the run (gate0_seeds3.csv and so on), so a
    later seed never skips Gate 0. Stage A requires a passed gate for every (dataset, seed) of the run.
  - The summary glob was adapted.
- **E11 stage9b_dplus_adaptive.py.**
  - RANK_RANGE, draw2_positions and apply_rank_range: the second draw of source rows, used through load_G by stage9c
    and stage9d. Second-draw rule: attack classes with 150 <= rank_in_class < 300, in the order of the first draw.
    On 2018 the two exclusions of the 2018 source-row rule also apply: near-duplicate DoS Slowloris rows, and rows
    already used by the first draw.
  - New bpilot phase: a full-size memory pilot of the b subset, seed 0, 5 steps, then scoring. It passes only if
    shared GPU memory stays below 0.5 GB and reserved below 6.5 GB.
  - main replaced: phases bpilot, attack and summary only; seeds 0 to 2; output folder
    results_rev2\stage9\adaptive_<out-tag> (default bsubset).
  - --rows-per-class (default 50, the first n rows per class of the saved random order).
  - --chunk is required (decision: 25, fallback 10); no chunk is read from an old pilot file.
  - Shared-memory Watchdog of stage9c (3 polls above 1 GB stop the process).
  - attack requires a passed bpilot at the same chunk.
  - Added "import os".
- **E12 stage9c_a8x.py.**
  - Attack loop: seeds outside, settings inside (seed by seed in the fixed order).
  - The interim per-seed D+ minus D line is not computed, so the comparison is not seen before all seeds finish.
  - The summary takes the base rows from rows_base or, for new seeds, from the Stage 9 scores (rows_rev2.base_rows_any).
  - main: --seeds (attack: new seeds); --rank-range LO HI (seeds 0 to 2, output stage9\a8x_draw2_r<LO>_<HI>).
- **E13 stage9d_a6x.py.**
  - Attack loop: seeds outside.
  - base_rows uses rows_rev2.base_rows_any.
  - New draw2_base phase: on the second draw, A1 (stage6c.a1_on, generator seed rng_seed + 7100 + 100 + 10 s + 50000)
    and A6 x 3 (select="A6", the A6 attack seeds), scored with the true D and D+ (stage9c score_rows).
  - main: --seeds, --rank-range, draw2_base.

## New files in src_rev2

| File | Purpose |
|---|---|
| \_\_init\_\_.py | importing any src_rev2 module installs the overlay and the guard |
| rev2paths.py | RevPath overlay, fallback whitelist, write guard, set_seeds |
| rows_rev2.py | per-seed rows for the unions: base rows (rows_base or Stage 9 scores), A8x, A6x, A8, second draw |
| cpu_analyses_rev2.py | the CPU analyses of Task 55 (results_rev2\cpu) |
| selftest_rev2paths.py | 33 CPU checks of the overlay and the guard |
| _make_copies.py | the mechanical copy step (refuses to overwrite) |
| run_rev2.ps1 | the GPU run order for Task 56 (not run in Task 55) |

## Diffs (unified, src against src_rev2, line endings ignored)

### src/config.py -> src_rev2/config.py

```diff
--- src/config.py
+++ src_rev2/config.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/config.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Default configuration for all stages.
 # Override any value from the command line with:
 #   --set section.key=value      (value parsed as JSON when possible, else kept as a string)
@@ -6,6 +7,7 @@
 import argparse
 import copy
 import json
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
 
@@ -86,7 +88,7 @@
         # "none" = uniform shuffling; "balanced" = sample rows with probability proportional to class weight.
         "sampler": "none",
         "ftt": {
-            "seeds": [0, 1, 2],
+            "seeds": [],
             "d_model": 96,
             "n_blocks": 3,
             "n_heads": 4,
```

### src/metrics.py -> src_rev2/metrics.py

```diff
--- src/metrics.py
+++ src_rev2/metrics.py
@@ -1,7 +1,9 @@
+# src_rev2 copy (Task 55) of src/metrics.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Classification metrics shared by Stage 2 (and later stages).
 import numpy as np
 import pandas as pd
 from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 
 def macro_f1(y_true, y_pred, n_classes):
```

### src/models/__init__.py -> src_rev2/models/__init__.py

```diff
--- src/models/__init__.py
+++ src_rev2/models/__init__.py
@@ -1 +1,2 @@
+# src_rev2 copy (Task 55) of src/models/__init__.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Model definitions.
```

### src/models/ft_transformer.py -> src_rev2/models/ft_transformer.py

```diff
--- src/models/ft_transformer.py
+++ src_rev2/models/ft_transformer.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/models/ft_transformer.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Small FT-Transformer (Gorishniy et al., 2021) for numeric tabular features.
 # Attention is implemented explicitly (Linear Q/K/V, softmax(QK^T / sqrt(d_head)) V) with no fused
 # SDPA / flash kernels, so that:
@@ -9,6 +10,7 @@
 import torch
 import torch.nn as nn
 import torch.nn.functional as F
+from src_rev2.rev2paths import RESULTS  # rev2 (M4): path overlay and write guard
 
 
 class FeatureTokenizer(nn.Module):
```

### src/preprocess.py -> src_rev2/preprocess.py

```diff
--- src/preprocess.py
+++ src_rev2/preprocess.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/preprocess.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Preprocessing fitted on the training split only:
 #   1. log1p on features that are non-negative on train and heavy-tailed (skewness > threshold);
 #      inputs to log1p are clipped at 0 so val/test negatives cannot produce NaN.
@@ -8,6 +9,7 @@
 
 import numpy as np
 from scipy.stats import skew
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 
 class Preprocessor:
```

### src/utils.py -> src_rev2/utils.py

```diff
--- src/utils.py
+++ src_rev2/utils.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/utils.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Shared helpers: run directories, logging, seeding and environment capture.
 import csv
 import json
@@ -11,9 +12,10 @@
 from pathlib import Path
 
 import numpy as np
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 ROOT = Path(__file__).resolve().parents[1]
-RESULTS = ROOT / "results"
+RESULTS = RESULTS
 RUN_INDEX = RESULTS / "run_log.csv"
 
 PACKAGES = ["numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "torch",
@@ -22,8 +24,14 @@
 
 def resolve(path_str):
     # Config paths are relative to the project root.
+    # rev2 (E1): "results" and "results/..." map to the overlay root RESULTS (results_rev2, read fallback to results).
     p = Path(path_str)
-    return p if p.is_absolute() else ROOT / p
+    if p.is_absolute():
+        return p
+    parts = p.parts
+    if parts and parts[0] == "results":
+        return RESULTS.joinpath(*parts[1:]) if len(parts) > 1 else RESULTS
+    return ROOT / p
 
 
 def set_seed(seed):
```

### src/stage2_train.py -> src_rev2/stage2_train.py

```diff
--- src/stage2_train.py
+++ src_rev2/stage2_train.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage2_train.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 2: preprocessing, FT-Transformer (several seeds), XGBoost baseline and a day-confound diagnostic.
 # Model selection uses validation macro-F1 only; the test split is only evaluated, never tuned on.
 #
@@ -12,11 +13,12 @@
 import torch.nn.functional as F
 import xgboost as xgb
 
-from src.config import load_config
-from src.metrics import by_day_report, confusion_long, macro_f1, per_class_report
-from src.models.ft_transformer import FTTransformer
-from src.preprocess import Preprocessor
-from src.utils import RESULTS, finish_run, resolve, set_seed, start_run
+from src_rev2.config import load_config
+from src_rev2.metrics import by_day_report, confusion_long, macro_f1, per_class_report
+from src_rev2.models.ft_transformer import FTTransformer
+from src_rev2.preprocess import Preprocessor
+from src_rev2.utils import RESULTS, finish_run, resolve, set_seed, start_run
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 
 def load_data(cfg, log):
@@ -234,9 +236,15 @@
 
 def main():
     cfg, overrides = load_config("Stage 2: train FT-Transformer and XGBoost; report per-class F1.")
+    set_seeds(cfg["stage2"]["ftt"]["seeds"], list(cfg["stage2"]["ftt"]["seeds"]), "new")   # rev2 (E2): checked first
     t_start = time.time()
     run_dir, log = start_run("stage2_train", cfg, overrides)
     s2 = cfg["stage2"]
+    # rev2 (E2): revision-2 mode trains only FT-Transformers of new seeds (no XGBoost, no day-confound model), with the
+    # SAVED Stage 2 preprocessing (results/stage2/preprocess.json, the one seeds 0 to 2 were trained with); the
+    # preprocessing and class-weight files are not rewritten. Checkpoints go to results_rev2/stage2/ftt_seed{s}.pt.
+    s2["models"] = ["ftt"]
+    set_seeds(s2["ftt"]["seeds"], list(s2["ftt"]["seeds"]), "new")
     out_dir = resolve(cfg["paths"]["stage2_dir"])
     out_dir.mkdir(parents=True, exist_ok=True)
     summary = {}
@@ -245,8 +253,8 @@
     K = len(classes)
 
     # Preprocessing (fit on train only).
-    pp = Preprocessor.fit(data["train"], feats, s2["preprocess"]["log1p_skew_threshold"], s2["preprocess"]["clip"])
-    pp.save(out_dir / "preprocess.json")
+    pp = Preprocessor.load(out_dir / "preprocess.json")          # rev2 (E2): saved preprocessing, not refitted
+    assert list(pp.features) == list(feats), "saved preprocessing does not match the Stage 1 features"
     Xs, pp_stats = {}, {}
     for split in ("train", "val", "test"):
         st = {}
@@ -267,7 +275,8 @@
     class_w, counts = make_class_weights(y["train"], K, s2["class_weight"])
     cw_df = pd.DataFrame({"class": classes, "train_count": counts.astype(int), "weight": class_w})
     cw_df.to_csv(RESULTS / "stage2_class_weights.csv", index=False)
-    (out_dir / "class_weights.json").write_text(json.dumps(dict(zip(classes, class_w.tolist())), indent=2))
+    saved_cw = json.loads((out_dir / "class_weights.json").read_text(encoding="utf-8"))   # rev2 (E2): check, no write
+    assert np.allclose([saved_cw[k] for k in classes], class_w, rtol=1e-12, atol=0), "class weights differ from saved"
     log.info(f"Class weights ({s2['class_weight']}), sampler={s2['sampler']}:\n{cw_df.to_string(index=False)}")
 
     reports, confs, bydays = [], [], []
@@ -364,7 +373,7 @@
         log.info("Day confusion (benign test):\n" + dc_cm.to_string())
         log.info("Top day-predictive features:\n" + imp_df.head(10).to_string(index=False))
 
-    for p in RESULTS.glob("stage2_*.csv"):
+    for p in RESULTS.new.glob("stage2_*.csv"):          # rev2 (E2): only the files of this run
         (run_dir / p.name).write_bytes(p.read_bytes())
     finish_run(run_dir, log, summary, t_start)
 
```

### src/stage3_explain.py -> src_rev2/stage3_explain.py

```diff
--- src/stage3_explain.py
+++ src_rev2/stage3_explain.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage3_explain.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 3: attention vs attribution agreement and faithfulness on CLEAN test data (no attack yet).
 # Read-only on results/stage1 and results/stage2. Writes raw float16 tensors to results/stage3/,
 # summary tables to results/stage3_*.csv and a run dir under results/runs/.
@@ -52,12 +53,13 @@
 from captum.attr import GradientShap, IntegratedGradients
 from scipy.stats import hypergeom, rankdata
 
-from src import config as cfgmod
-from src.config import load_config
-from src.models.ft_transformer import FeatureTokenizer, FTTransformer
-from src.preprocess import Preprocessor
-from src.stage2_train import predict_torch
-from src.utils import RESULTS, finish_run, resolve, start_run
+from src_rev2 import config as cfgmod
+from src_rev2.config import load_config
+from src_rev2.models.ft_transformer import FeatureTokenizer, FTTransformer
+from src_rev2.preprocess import Preprocessor
+from src_rev2.stage2_train import predict_torch
+from src_rev2.utils import RESULTS, finish_run, resolve, start_run
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 # Stage 3 defaults, registered into the shared config at runtime so --set stage3.<key>=... works.
 STAGE3 = {
@@ -65,7 +67,7 @@
     "sel_seed": 2026,
     "n_per_class": 500,
     "min_per_class": 50,
-    "seeds": [0, 1, 2],
+    "seeds": [],
     "pilot_n_per_class": 20,
     "pilot_seeds": [0],
     "topk": [1, 3, 5, 10, 20, 36],
```

### src/stage4_attack.py -> src_rev2/stage4_attack.py

```diff
--- src/stage4_attack.py
+++ src_rev2/stage4_attack.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage4_attack.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 4 and 5: white-box attacks on the FT-Transformer and faithfulness of explanations under attack.
 #
 # Targets: each FT-T seed, attacked on its own weights. Rows: the Stage 3 explanation set (test rows correct for
@@ -37,18 +38,19 @@
 import pandas as pd
 import torch
 
-from src import config as cfgmod
-from src.config import load_config
-from src.preprocess import Preprocessor
-from src.stage3_explain import (attention_variants, class_rows, curve_metrics, integrated_gradients, jaccard,
+from src_rev2 import config as cfgmod
+from src_rev2.config import load_config
+from src_rev2.preprocess import Preprocessor
+from src_rev2.stage3_explain import (attention_variants, class_rows, curve_metrics, integrated_gradients, jaccard,
                                 load_ftt, occlusion, perturbation_curves, ranking, rowwise_spearman)
-from src.stage4_constraints import (CONTROLS, DERIVED, TorchPreprocessor, check_validity, derive, freeze_mask,
+from src_rev2.stage4_constraints import (CONTROLS, DERIVED, TorchPreprocessor, check_validity, derive, freeze_mask,
                                     load_spec_csv, make_context, preprocessing_equivalence, project)
-from src.utils import RESULTS, finish_run, resolve, start_run
+from src_rev2.utils import RESULTS, finish_run, resolve, start_run
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 STAGE4 = {
     "pilot": False,
-    "seeds": [0, 1, 2],
+    "seeds": [],
     "pilot_seeds": [0],
     "n_per_class": 150,
     "pilot_n_per_class": 20,
```

### src/stage4_constraints.py -> src_rev2/stage4_constraints.py

```diff
--- src/stage4_constraints.py
+++ src_rev2/stage4_constraints.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage4_constraints.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 4 constraint model for protocol-valid adversarial flows in RAW feature space.
 #
 # Contents
@@ -28,8 +29,9 @@
 import pandas as pd
 import torch
 
-from src.preprocess import Preprocessor
-from src.utils import RESULTS, resolve
+from src_rev2.preprocess import Preprocessor
+from src_rev2.utils import RESULTS, resolve
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 CONSTRAINTS_CSV = RESULTS / "stage4_constraints.csv"
 WIN_MAX = 65535.0          # TCP window field is 16 bits (no window scaling in the initial SYN)
@@ -658,7 +660,7 @@
 
 def main():
     import time
-    from src.stage3_explain import load_ftt
+    from src_rev2.stage3_explain import load_ftt
     s1, s2 = resolve("results/stage1"), resolve("results/stage2")
     feats = json.loads((s1 / "features.json").read_text(encoding="utf-8"))
     t0 = time.time()
```

### src/stage4b_followup.py -> src_rev2/stage4b_followup.py

```diff
--- src/stage4b_followup.py
+++ src_rev2/stage4b_followup.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage4b_followup.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 4 pilot follow-up: diagnostics and a small pilot extension (seed 0, the same 20 rows per attack class).
 # Read-only on every earlier output; writes to results/stage4/pilot_followup/ only.
 #
@@ -26,15 +27,16 @@
 import pandas as pd
 import torch
 
-from src import config as cfgmod
-from src.config import load_config
-from src.preprocess import Preprocessor
-from src.stage3_explain import (attention_variants, class_rows, curve_metrics, integrated_gradients, load_ftt,
+from src_rev2 import config as cfgmod
+from src_rev2.config import load_config
+from src_rev2.preprocess import Preprocessor
+from src_rev2.stage3_explain import (attention_variants, class_rows, curve_metrics, integrated_gradients, load_ftt,
                                 occlusion, perturbation_curves, ranking, rowwise_spearman)
-from src.stage4_attack import STAGE4, TARGET_MAP, attn_term, make_objective, other_max, pgd, rollout_cls
-from src.stage4_constraints import (CONTROLS, DERIVED, SPEC, TorchPreprocessor, check_validity, derive, freeze_mask,
+from src_rev2.stage4_attack import STAGE4, TARGET_MAP, attn_term, make_objective, other_max, pgd, rollout_cls
+from src_rev2.stage4_constraints import (CONTROLS, DERIVED, SPEC, TorchPreprocessor, check_validity, derive, freeze_mask,
                                     load_spec_csv, make_context, project, repair)
-from src.utils import finish_run, resolve, start_run
+from src_rev2.utils import finish_run, resolve, start_run
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 STAGE4B = {
     "parts": ["binding", "intbudget", "eps_ext", "stiffness", "sensitivity", "static", "reporting", "cost"],
@@ -103,7 +105,14 @@
     S.model, _ = load_ftt(s2 / f"ftt_seed{seed}.pt", dev)
     for p in S.model.parameters():
         p.requires_grad_(False)
-    ig = np.load(s3 / f"attr_seed{seed}.npz")["ig_zero"][S.pos].astype(np.float32)
+    # rev2 (E5): new seeds have no Stage 3 attributions (the clean explanations stay at 3 seeds, DECISIONS_rev2
+    # item 2); the clean top-k IG ranking is used only by A2 / A3, so without the file it is left out (A1 only).
+    fa = s3 / f"attr_seed{seed}.npz"
+    if not fa.exists():
+        S.top = S.bot = S.mass0 = None
+        S.dev = dev
+        return S
+    ig = np.load(fa)["ig_zero"][S.pos].astype(np.float32)
     order = ranking(np.abs(ig), np.random.default_rng(c["rng_seed"] + 11))   # same tie-break as the pilot
     S.top = torch.from_numpy(order[:, :c["a2_k"]].copy()).to(dev)
     S.bot = torch.from_numpy(order[:, -c["a2_k"]:].copy()).to(dev)
```

### src/stage5_fullrun.py -> src_rev2/stage5_fullrun.py

```diff
--- src/stage5_fullrun.py
+++ src_rev2/stage5_fullrun.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage5_fullrun.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 4/5 full run (approved configuration R1 with the 2026-10-05 changes).
 #
 # Per FT-T seed (sequentially 0, 1, 2; each attacked on its own weights), up to 150 rows per attack class from the
@@ -31,20 +32,21 @@
 import pandas as pd
 import torch
 
-from src import config as cfgmod
-from src.config import load_config
-from src.stage3_explain import class_rows, jaccard, ranking, rowwise_spearman
-from src.stage4_attack import STAGE4, explain, faith_metrics, make_objective, other_max, rel_perturbation
-from src.stage4_constraints import CONTROLS, DERIVED, make_context, project
-from src.stage4b_followup import attn_vec, fwd_raw, fwd_z, mass, setup, validity
-from src.stage3_explain import perturbation_curves
-from src.utils import ROOT, finish_run, resolve, start_run
+from src_rev2 import config as cfgmod
+from src_rev2.config import load_config
+from src_rev2.stage3_explain import class_rows, jaccard, ranking, rowwise_spearman
+from src_rev2.stage4_attack import STAGE4, explain, faith_metrics, make_objective, other_max, rel_perturbation
+from src_rev2.stage4_constraints import CONTROLS, DERIVED, make_context, project
+from src_rev2.stage4b_followup import attn_vec, fwd_raw, fwd_z, mass, setup, validity
+from src_rev2.stage3_explain import perturbation_curves
+from src_rev2.utils import ROOT, finish_run, resolve, start_run
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 E6 = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
 E3 = [0.25, 0.5, 1.0]
 U4 = [0.05, 0.1, 0.25, 0.5]
 STAGE5 = {
-    "seeds": [0, 1, 2],
+    "seeds": [],
     "n_per_class": 150,
     # (mode, attack name, eps list)
     "settings": [["constrained", "A0", E6], ["constrained", "A1", E6], ["constrained", "A1b", E6],
@@ -58,8 +60,11 @@
     "headline_max_eps": 1.0,
     "a3_key_offset": 1e7,
     "out_dir": "results/stage5",
+    # rev2 (E4): revision-2 mode, only constrained A1 at the eps of a1_eps for new seeds (DECISIONS_rev2 item 2)
+    "a1_only": True,
+    "a1_eps": [1.0],
     # Append per-seed and final entries to PROGRESS.md (off for smoke tests).
-    "progress_log": True,
+    "progress_log": False,          # rev2 (E4): no PROGRESS entries (they would go to results_rev2/PROGRESS_rev2.md)
 }
 SHIFT = ["attn_rollout", "attn_mean", "attn_last", "ig_zero", "occlusion"]
 MARGIN_M = ["del_auc_margin", "ins_auc_margin", "aopc_gap_margin", "comp_margin@5", "comp_margin@10",
@@ -67,7 +72,7 @@
 PROB_M = ["p_full", "margin_full", "del_auc", "ins_auc", "aopc_gap", "del_auc_norm", "ins_auc_norm", "aopc_gap_norm",
           "comp@5", "comp@10", "comp@20", "suff@5", "suff@10", "suff@20"]
 FLIPPED_LIKE = {"flipped", "to_benign", "to_target", "to_other_attack"}
-PROGRESS = ROOT / "PROGRESS.md"
+PROGRESS = RESULTS / "PROGRESS_rev2.md"
 
 
 # ---------------------------------------------------------------- keep-awake (Windows)
@@ -321,6 +326,38 @@
     torch.cuda.empty_cache()
 
 
+# ---------------------------------------------------------------- rev2 (E4): A1 only
+
+def a1_only_seed(S, c, sdir, log, eps_list):
+    # Constrained A1 exactly as run_seed (run_setting, same generator seed), without explanations or evaluation; the
+    # independent checker must accept every row. Writes adv_raw_constrained_A1_eps{eps}.npz (x_adv, pos: the file the
+    # detector stages read) and a1only_constrained_A1_eps{eps}.parquet with the clean prediction of this seed on every
+    # source row (DECISIONS_rev2 item 3: rows that seed s misclassifies are dropped for seed s in the analysis).
+    with torch.no_grad():
+        pred = S.model(S.Z0).argmax(1).cpu().numpy()
+    log.info(f"seed {S.seed}: {len(S.pos)} source rows, clean predicted as label: {int((pred == S.y_np).sum())}")
+    for eps in eps_list:
+        tag = f"constrained_A1_eps{eps:g}"
+        f_pq = sdir / f"a1only_{tag}.parquet"
+        if f_pq.exists():
+            continue
+        t0 = time.time()
+        kind, z, z_last, X = run_setting(S, c, "constrained", "A1", eps)
+        valid, viol = validity(S, X, eps)
+        if not valid.all():
+            raise SystemExit(f"STOP: seed {S.seed} {tag}: {int((~valid).sum())} invalid rows "
+                             f"({[k for k, v in viol.items() if v.any()]})")
+        with torch.no_grad():
+            lg = S.model(z)
+        flip = (lg.argmax(1) == 0).cpu().numpy()                 # label id 0 = benign on both datasets
+        np.savez_compressed(sdir / f"adv_raw_{tag}.npz", x_adv=X, pos=S.pos)
+        pd.DataFrame({"seed": S.seed, "eps": eps, "pos": S.pos, "class": S.cls_rows, "label_id": S.y_np,
+                      "clean_pred": pred, "clean_correct": pred == S.y_np, "flipped": flip, "valid": valid,
+                      "margin": (lg[:, 0] - lg[:, 1:].amax(1)).cpu().numpy(),
+                      "t_attack_s": time.time() - t0}).to_parquet(f_pq, index=False)
+        log.info(f"seed {S.seed} {tag}: success {flip.mean():.3f}, valid {valid.mean():.3f} [{time.time() - t0:.0f} s]")
+
+
 # ---------------------------------------------------------------- summaries
 
 def load_seed(sdir):
@@ -481,6 +518,7 @@
     cfgmod.DEFAULTS.setdefault("stage5", {**copy.deepcopy(STAGE4), **copy.deepcopy(STAGE5)})
     cfg, overrides = load_config("Stage 4/5 full run.")
     c = cfg["stage5"]
+    set_seeds(c["seeds"], list(c["seeds"]), "new")             # rev2 (E4): checked before any run folder or GPU work
     if not c["progress_log"]:
         global append_progress
         append_progress = lambda text: log.info("[progress entry, not written]\n" + text)
@@ -494,6 +532,18 @@
         lm = json.loads(resolve("results/stage1/label_map.json").read_text(encoding="utf-8"))
         classes = [k for k, _ in sorted(lm.items(), key=lambda kv: kv[1])]
         done = []
+        set_seeds(c["seeds"], list(c["seeds"]), "new")         # rev2 (E4): new seeds only, given explicitly
+        if c["a1_only"]:
+            for s in c["seeds"]:
+                sdir = out / f"seed{s}"
+                sdir.mkdir(parents=True, exist_ok=True)
+                S = setup(c, dev, c["n_per_class"], s)
+                S.seed = s
+                a1_only_seed(S, c, sdir, log, c["a1_eps"])
+                del S
+                torch.cuda.empty_cache()
+            finish_run(run_dir, log, {"seeds": c["seeds"], "a1_only": True}, t0)
+            return
         for s in c["seeds"]:
             ts = time.time()
             run_seed(c, s, dev, log, out)
```

### src/stage6_defense.py -> src_rev2/stage6_defense.py

```diff
--- src/stage6_defense.py
+++ src_rev2/stage6_defense.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage6_defense.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 6 PILOT: attention-attribution consistency as an adversarial-evasion detector, its baselines, and an
 # adaptive attacker that knows the detector.
 #
@@ -34,15 +35,16 @@
 from sklearn.pipeline import make_pipeline
 from sklearn.preprocessing import StandardScaler
 
-from src import config as cfgmod
-from src.config import load_config
-from src.preprocess import Preprocessor
-from src.stage3_explain import integrated_gradients, jaccard, load_ftt, ranking, rowwise_spearman
-from src.stage4_attack import STAGE4, rollout_cls
-from src.stage4_constraints import (TorchPreprocessor, check_validity, derive, freeze_mask, load_spec_csv,
+from src_rev2 import config as cfgmod
+from src_rev2.config import load_config
+from src_rev2.preprocess import Preprocessor
+from src_rev2.stage3_explain import integrated_gradients, jaccard, load_ftt, ranking, rowwise_spearman
+from src_rev2.stage4_attack import STAGE4, rollout_cls
+from src_rev2.stage4_constraints import (TorchPreprocessor, check_validity, derive, freeze_mask, load_spec_csv,
                                     make_context, project)
-from src.stage4b_followup import attn_vec
-from src.utils import ROOT, finish_run, resolve, start_run
+from src_rev2.stage4b_followup import attn_vec
+from src_rev2.utils import ROOT, finish_run, resolve, start_run
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 STAGE6 = {
     "pilot": True,
```

### src/stage6b_defense.py -> src_rev2/stage6b_defense.py

```diff
--- src/stage6b_defense.py
+++ src_rev2/stage6b_defense.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage6b_defense.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 6 PILOT v2: corrected evaluation protocol for the attention-attribution consistency detector.
 #
 # v1 problem: every positive (successful evasion) is predicted benign while every negative was an attack-class row,
@@ -29,15 +30,16 @@
 import pandas as pd
 import torch
 
-from src import config as cfgmod
-from src.config import load_config
-from src.preprocess import Preprocessor
-from src.stage3_explain import integrated_gradients, jaccard, load_ftt, ranking, rowwise_spearman
-from src.stage4_attack import STAGE4, rollout_cls
-from src.stage4_constraints import TorchPreprocessor, check_validity, derive, load_spec_csv, make_context, project
-from src.stage6_defense import (BENIGN, STAGE6, Baselines, a0_rows, a4_attack, attention_and_logits, cv_gain,
+from src_rev2 import config as cfgmod
+from src_rev2.config import load_config
+from src_rev2.preprocess import Preprocessor
+from src_rev2.stage3_explain import integrated_gradients, jaccard, load_ftt, ranking, rowwise_spearman
+from src_rev2.stage4_attack import STAGE4, rollout_cls
+from src_rev2.stage4_constraints import TorchPreprocessor, check_validity, derive, load_spec_csv, make_context, project
+from src_rev2.stage6_defense import (BENIGN, STAGE6, Baselines, a0_rows, a4_attack, attention_and_logits, cv_gain,
                                 grad_x_input, make_rows, norm_abs)
-from src.utils import finish_run, resolve, start_run
+from src_rev2.utils import finish_run, resolve, start_run
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 STAGE6B = {
     "n_test_benign": 1000,
```

### src/stage6c_defense.py -> src_rev2/stage6c_defense.py

```diff
--- src/stage6c_defense.py
+++ src_rev2/stage6c_defense.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage6c_defense.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 6 PILOT v3: a learned defender D and a fully adaptive attacker A6 that targets D.
 #
 # Defender D (per eps): standardised logistic regression on [msp, margin, mahalanobis_benign, knn5_benign]
@@ -31,15 +32,16 @@
 from sklearn.linear_model import LogisticRegression
 from sklearn.preprocessing import StandardScaler
 
-from src import config as cfgmod
-from src.config import load_config
-from src.preprocess import Preprocessor
-from src.stage3_explain import load_ftt
-from src.stage4_attack import STAGE4, make_objective, pgd, rollout_cls
-from src.stage4_constraints import TorchPreprocessor, check_validity, derive, load_spec_csv, make_context, project
-from src.stage6_defense import BENIGN, STAGE6, Baselines, cv_gain, make_rows
-from src.stage6b_defense import STAGE6B, a5_attack, auroc, boot, detector_scores
-from src.utils import finish_run, resolve, start_run
+from src_rev2 import config as cfgmod
+from src_rev2.config import load_config
+from src_rev2.preprocess import Preprocessor
+from src_rev2.stage3_explain import load_ftt
+from src_rev2.stage4_attack import STAGE4, make_objective, pgd, rollout_cls
+from src_rev2.stage4_constraints import TorchPreprocessor, check_validity, derive, load_spec_csv, make_context, project
+from src_rev2.stage6_defense import BENIGN, STAGE6, Baselines, cv_gain, make_rows
+from src_rev2.stage6b_defense import STAGE6B, a5_attack, auroc, boot, detector_scores
+from src_rev2.utils import finish_run, resolve, start_run
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 STAGE6C = {
     "kappa_a6": 10.0,
```

### src/stage6d_final.py -> src_rev2/stage6d_final.py

```diff
--- src/stage6d_final.py
+++ src_rev2/stage6d_final.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage6d_final.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 6 FINAL: learned defenders D and D_plus against adaptive attackers, 3 seeds, eps 0.5 and 1.0.
 #
 # Defenders (per seed and eps, trained ONLY on validation data):
@@ -40,21 +41,22 @@
 from sklearn.linear_model import LinearRegression, LogisticRegression
 from sklearn.preprocessing import StandardScaler
 
-from src import config as cfgmod
-from src.config import load_config
-from src.preprocess import Preprocessor
-from src.stage3_explain import load_ftt
-from src.stage4_attack import STAGE4, rollout_cls
-from src.stage4_constraints import TorchPreprocessor, check_validity, derive, load_spec_csv, make_context, project
-from src.stage5_fullrun import keep_awake, md
-from src.stage6_defense import BENIGN, STAGE6, Baselines, make_rows
-from src.stage6b_defense import STAGE6B, auroc, boot, detector_scores
-from src.stage6c_defense import FEATS_D, STAGE6C, a1_on, feats_np, feats_torch
-from src.utils import ROOT, finish_run, resolve, start_run
+from src_rev2 import config as cfgmod
+from src_rev2.config import load_config
+from src_rev2.preprocess import Preprocessor
+from src_rev2.stage3_explain import load_ftt
+from src_rev2.stage4_attack import STAGE4, rollout_cls
+from src_rev2.stage4_constraints import TorchPreprocessor, check_validity, derive, load_spec_csv, make_context, project
+from src_rev2.stage5_fullrun import keep_awake, md
+from src_rev2.stage6_defense import BENIGN, STAGE6, Baselines, make_rows
+from src_rev2.stage6b_defense import STAGE6B, auroc, boot, detector_scores
+from src_rev2.stage6c_defense import FEATS_D, STAGE6C, a1_on, feats_np, feats_torch
+from src_rev2.utils import ROOT, finish_run, resolve, start_run
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 STAGE6D = {
     "smoke": False,
-    "seeds": [0, 1, 2],
+    "seeds": [],
     "n_per_class": 150,
     "n_heldout": 50000,
     "lambdas": [1.0, 100.0],
@@ -64,12 +66,14 @@
     "min_val_auroc": 0.9,
     "C_plus": 1.0,
     "out_dir": "results/stage6/final",
-    "progress_log": True,
+    "progress_log": False,          # rev2 (E7): no PROGRESS entries
+    "eps": [1.0],                   # rev2 (E7): eps 1 only (DECISIONS_rev2 item 2)
+    "rev2_skip_A7": True,           # rev2 (E7): A7 is not in the revision-2 scope (DECISIONS_rev2 item 2)
     # Rows per attack chunk (A7 needs double backprop through attention; 8 GB VRAM).
     "attack_chunk": 500,
 }
 SURR = "cons_rollout_gxi_cos"
-PROGRESS = ROOT / "PROGRESS.md"
+PROGRESS = RESULTS / "PROGRESS_rev2.md"
 
 
 class StopRun(Exception):
@@ -345,9 +349,11 @@
         for lam in c["lambdas"]:
             attacks.append((f"A6_lam{lam:g}", (terms_D(model, G.tp, G.base, D), D.thr, lam, None)))
         attacks.append((f"A6norm_w{c['norm_w']:g}", (terms_D(model, G.tp, G.base, D), D.thr, 0.0, c["norm_w"])))
-        for lam in c["lambdas"]:
-            attacks.append((f"A7_lam{lam:g}", (terms_Dplus(model, G.tp, G.base, Dp, surr), Dp.thr, lam, None)))
-        attacks.append((f"A7norm_w{c['norm_w']:g}", (terms_Dplus(model, G.tp, G.base, Dp, surr), Dp.thr, 0.0, c["norm_w"])))
+        if not c.get("rev2_skip_A7", False):          # rev2 (E7)
+            for lam in c["lambdas"]:
+                attacks.append((f"A7_lam{lam:g}", (terms_Dplus(model, G.tp, G.base, Dp, surr), Dp.thr, lam, None)))
+            attacks.append((f"A7norm_w{c['norm_w']:g}", (terms_Dplus(model, G.tp, G.base, Dp, surr), Dp.thr, 0.0,
+                                                          c["norm_w"])))
         if s == c["ablation_seed"]:
             Fvb = feats_np(model, G.Zben_va[torch.from_numpy(held_idx).to(dev)], G.base)
             for f in ("msp", "knn5_benign"):
@@ -529,6 +535,7 @@
                                            **copy.deepcopy(STAGE6C), **copy.deepcopy(STAGE6D)})
     cfg, overrides = load_config("Stage 6 final.")
     c = cfg["stage6d"]
+    set_seeds(c["seeds"], list(c["seeds"]), "new")             # rev2 (E7): checked before any run folder or GPU work
     if c["smoke"]:
         c.update(seeds=[0], n_per_class=3, steps=2, val_per_class=5, d_train_neg=2000, n_heldout=3000,
                  n_test_benign=300, n_boot=20, progress_log=False, out_dir=c["out_dir"] + "_smoke")
@@ -546,6 +553,7 @@
         if hours > c["max_hours"]:
             raise StopRun(f"runtime estimate {hours:.2f} h > {c['max_hours']} h")
         all_res, all_def = [], []
+        set_seeds(c["seeds"], list(c["seeds"]), "new")         # rev2 (E7): new seeds only, given explicitly
         for s in c["seeds"]:
             ts = time.time()
             R, dfn = run_seed(c, s, G, dev, log, out)
```

### src/stage6e_strong.py -> src_rev2/stage6e_strong.py

```diff
--- src/stage6e_strong.py
+++ src_rev2/stage6e_strong.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage6e_strong.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 6e: a stronger attacker against D_plus (eps 1.0, seeds 0 and 2).
 #
 # The saved Stage 6 FINAL defenders (results/stage6/final/seed{s}/defenders_eps1.pkl), test negatives
@@ -37,25 +38,26 @@
 from scipy.stats import spearmanr
 from sklearn.linear_model import LinearRegression
 
-from src import config as cfgmod
-from src.config import load_config
-from src.stage3_explain import load_ftt
-from src.stage4_attack import STAGE4, rollout_cls
-from src.stage4_constraints import derive
-from src.stage5_fullrun import keep_awake, md
-from src.stage6_defense import BENIGN, STAGE6
-from src.stage6b_defense import STAGE6B, auroc, boot, detector_scores
-from src.stage6c_defense import FEATS_D, STAGE6C, a1_on, feats_torch
-from src.stage6d_final import (STAGE6D, LinearDefender, StopRun, attack_loop, check_valid_or_stop,  # noqa: F401
+from src_rev2 import config as cfgmod
+from src_rev2.config import load_config
+from src_rev2.stage3_explain import load_ftt
+from src_rev2.stage4_attack import STAGE4, rollout_cls
+from src_rev2.stage4_constraints import derive
+from src_rev2.stage5_fullrun import keep_awake, md
+from src_rev2.stage6_defense import BENIGN, STAGE6
+from src_rev2.stage6b_defense import STAGE6B, auroc, boot, detector_scores
+from src_rev2.stage6c_defense import FEATS_D, STAGE6C, a1_on, feats_torch
+from src_rev2.stage6d_final import (STAGE6D, LinearDefender, StopRun, attack_loop, check_valid_or_stop,  # noqa: F401
                                load_common, paired_boot, plus_features)
-from src.utils import ROOT, finish_run, resolve, start_run
+from src_rev2.utils import ROOT, finish_run, resolve, start_run
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 STAGE6E = {
-    "seeds_e": [0, 2],
+    "seeds_e": [],
     "eps_e": 1.0,
     "ig_steps_loss": 8,
     "tau": 0.1,
-    "chunk_candidates": [250, 100, 50],
+    "chunk_candidates": [100, 50],     # rev2 (E8): as the published seed 1 run (no 250, it can spill on Windows)
     "max_hours_e": 3.0,
     "n_val_benign_check": 2000,
     "estimate_rows": 500,
@@ -63,10 +65,10 @@
     "out_dir_e": "results/stage6/strong",
     "src_dir_e": "results/stage6/final",
     # Append PROGRESS.md entries (off for smoke tests).
-    "progress_log_e": True,
+    "progress_log_e": False,           # rev2 (E8): no PROGRESS entries
 }
-OLD = ["A1", "A6_lam1", "A6_lam100", "A6norm_w0.5", "A7_lam1", "A7_lam100", "A7norm_w0.5"]
-PROGRESS = ROOT / "PROGRESS.md"
+OLD = ["A1", "A6_lam1", "A6_lam100", "A6norm_w0.5"]     # rev2 (E8): no A7 rows in revision 2 (stage6d E7)
+PROGRESS = RESULTS / "PROGRESS_rev2.md"
 
 
 # ---------------------------------------------------------------- differentiable consistency features
@@ -260,6 +262,7 @@
                                            **copy.deepcopy(STAGE6C), **copy.deepcopy(STAGE6D), **copy.deepcopy(STAGE6E)})
     cfg, overrides = load_config("Stage 6e: stronger attacker against D_plus.")
     c = cfg["stage6e"]
+    set_seeds(c["seeds_e"], list(c["seeds_e"]), "new")       # rev2 (E8): new seeds only, given explicitly
     eps = c["eps_e"]
     src, out = resolve(c["src_dir_e"]), resolve(c["out_dir_e"])
     out.mkdir(parents=True, exist_ok=True)
```

### src/stage7b_prepare_train_2018.py -> src_rev2/stage7b_prepare_train_2018.py

```diff
--- src/stage7b_prepare_train_2018.py
+++ src_rev2/stage7b_prepare_train_2018.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage7b_prepare_train_2018.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 7b: prepare LycoS-Unicas-IDS2018 and train the FT-Transformer (3 seeds) and XGBoost, with the Stage 2
 # recipe unchanged (no tuning on 2018). No explanations, no attacks.
 #
@@ -31,19 +32,20 @@
 import torch
 from sklearn.model_selection import train_test_split
 
-from src import config as cfgmod
-from src.metrics import confusion_long, per_class_report
-from src.preprocess import Preprocessor
-from src.stage2_train import make_class_weights, predict_torch, predict_xgb, train_ftt, train_xgb
-from src.stage4_constraints import CLASS_FAMILY, FAMILY_FREEZE, load_spec_csv
-from src.stage5_fullrun import md
-from src.utils import ROOT, finish_run, resolve, start_run
+from src_rev2 import config as cfgmod
+from src_rev2.metrics import confusion_long, per_class_report
+from src_rev2.preprocess import Preprocessor
+from src_rev2.stage2_train import make_class_weights, predict_torch, predict_xgb, train_ftt, train_xgb
+from src_rev2.stage4_constraints import CLASS_FAMILY, FAMILY_FREEZE, load_spec_csv
+from src_rev2.stage5_fullrun import md
+from src_rev2.utils import ROOT, finish_run, resolve, start_run
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 PQ = ROOT / "data" / "lycos-unicas-ids2018" / "parquet" / "LycoS-Unicas-IDS2018.parquet"
-OUT = ROOT / "results" / "stage7"
+OUT = RESULTS / "stage7"
 DATA = OUT / "data"
 SEED = 2026
-SEEDS = [0, 1, 2]
+SEEDS = []
 REMOVE = ["FTP-Patator", "DoS Slowhttptest"]
 MERGE = {"Benign": "benign", "Bot": "bot", "DDoS LOIC-HTTP": "ddos", "DDoS HOIC": "ddos", "DDoS LOIC-UDP": "ddos",
          "DoS GoldenEye": "dos_goldeneye", "DoS Hulk": "dos_hulk", "DoS Slowloris": "dos_slowloris",
@@ -233,6 +235,14 @@
 # ---------------------------------------------------------------- main
 
 def main():
+    # rev2 (E3): training part only (no data preparation, no XGBoost, no leakage check, no PROGRESS entry); the saved
+    # 2018 data and preprocessing (results/stage7/data, results/stage7/preprocess.json) are read, not rewritten;
+    # seeds from --seeds (new seeds only); checkpoints go to results_rev2/stage7/seed{s}/ftt.pt.
+    import argparse
+    ap = argparse.ArgumentParser(description="src_rev2 Stage 7b: train FT-Transformers of new seeds on 2018.")
+    ap.add_argument("--seeds", nargs="+", type=int, required=True)
+    a = ap.parse_args()
+    set_seeds(SEEDS, a.seeds, "new")
     cfg = copy.deepcopy(cfgmod.DEFAULTS)                      # Stage 2 settings, unchanged
     OUT.mkdir(parents=True, exist_ok=True)
     t_start = time.time()
@@ -246,7 +256,9 @@
                             for c, f in fam.items())
         if "MISSING" in fam.values():
             raise StopRun(f"class names missing from stage4_constraints.CLASS_FAMILY: {fam}")
-        prep = prepare(log)
+        prep = None                                            # rev2 (E3): no data preparation
+        for f in ("train", "val", "test"):
+            assert (DATA / f"{f}.parquet").exists(), f"missing saved 2018 data: {f}.parquet"
         feats = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
         label_map = json.loads((DATA / "label_map.json").read_text(encoding="utf-8"))
         classes = [c for c, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
@@ -261,6 +273,7 @@
         if ppf.exists():
             pp = Preprocessor.load(ppf)
         else:
+            raise StopRun("rev2 (E3): the saved 2018 preprocessing results/stage7/preprocess.json is missing")
             pp = Preprocessor.fit(data["train"], feats, cfg["stage2"]["preprocess"]["log1p_skew_threshold"],
                                   cfg["stage2"]["preprocess"]["clip"])
             pp.save(ppf)
@@ -308,6 +321,10 @@
             log.info(f"seed {s}: test macro-F1 {info['test_macro_f1']:.4f} ({info.get('train_time_s', 0):.0f} s)")
             if info["test_macro_f1"] < MIN_F1:
                 raise StopRun(f"seed {s} test macro-F1 {info['test_macro_f1']:.4f} < {MIN_F1}")
+        # rev2 (E3): stop here (training only)
+        pd.DataFrame(infos).to_csv(OUT / f"stage7b_rev2_train_seeds{'_'.join(map(str, SEEDS))}.csv", index=False)
+        finish_run(run_dir, log, {"seeds": SEEDS, "rev2": "training only"}, t_start)
+        return
         # ---- XGBoost (once)
         fx = OUT / "xgb_info.json"
         if fx.exists():
@@ -348,12 +365,12 @@
             pd.DataFrame(rows).to_csv(fl, index=False)
         leak = pd.read_csv(fl)
         entry = build_entry(prep, classes, rep, conf, infos, xinfo, leak, fam_txt, data, cfg)
-        with open(ROOT / "PROGRESS.md", "a", encoding="utf-8") as fh:
+        with open(RESULTS / "PROGRESS_rev2.md", "a", encoding="utf-8") as fh:
             fh.write(entry.rstrip() + "\n")
         (OUT / "stage7b_progress_entry.md").write_text(entry, encoding="utf-8")
     except StopRun as e:
         log.error(f"STOPPED: {e}")
-        with open(ROOT / "PROGRESS.md", "a", encoding="utf-8") as fh:
+        with open(RESULTS / "PROGRESS_rev2.md", "a", encoding="utf-8") as fh:
             fh.write(f"\n---\n\n## {datetime.now():%Y-%m-%d %H:%M}: Stage 7b stopped\n\nStop condition: {e}\n")
         finish_run(run_dir, log, {"stopped": str(e)}, t_start)
         sys.exit(2)
```

### src/stage7d_attack_2018.py -> src_rev2/stage7d_attack_2018.py

```diff
--- src/stage7d_attack_2018.py
+++ src_rev2/stage7d_attack_2018.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage7d_attack_2018.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 7d: constrained attacks and faithfulness under attack on LycoS-Unicas-IDS2018 (Stage 4/5 equivalent).
 # Replicates the final 2017 Stage 5 pipeline (src/stage5_fullrun.py, after the user-approved _clamp_std fix in
 # src/stage4_constraints.py) with no methodological change and no tuning. No defenders.
@@ -43,18 +44,20 @@
 import pandas as pd
 import torch
 
-from src import config as cfgmod
-from src.config import load_config
-from src.preprocess import Preprocessor
-from src.stage3_explain import load_ftt, ranking
-from src.stage4_attack import STAGE4, TARGET_MAP, explain
-from src.stage4_constraints import (CLASS_FAMILY, CONTROLS, FAMILY_FREEZE, TorchPreprocessor, check_validity,
+from src_rev2 import config as cfgmod
+from src_rev2.config import load_config
+from src_rev2.preprocess import Preprocessor
+from src_rev2.stage3_explain import load_ftt, ranking
+from src_rev2.stage4_attack import STAGE4, TARGET_MAP, explain
+from src_rev2.stage4_constraints import (CLASS_FAMILY, CONTROLS, FAMILY_FREEZE, TorchPreprocessor, check_validity,
                                     freeze_mask, load_spec_csv, preprocessing_equivalence, relations,
                                     zero_floor_scales)
-from src.stage4b_followup import Setup, attn_vec, mass
-from src.stage5_fullrun import (STAGE5, evaluate, faith, importances, keep_awake, load_seed, md, run_setting,
+from src_rev2.stage4b_followup import Setup, attn_vec, mass
+from src_rev2.stage5_fullrun import a1_only_seed  # rev2 (E6)
+from src_rev2.stage5_fullrun import (STAGE5, evaluate, faith, importances, keep_awake, load_seed, md, run_setting,
                                 tables)
-from src.utils import ROOT, finish_run, resolve, start_run
+from src_rev2.utils import ROOT, finish_run, resolve, start_run
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 STAGE7D = {
     "out_dir": "results/stage7/stage7d",
@@ -66,7 +69,7 @@
     # Relative attack cost of a setting vs one plain PGD setting (A3norm: two backward passes, as in Stage 5).
     "a3norm_cost": 1.4,
 }
-D7 = ROOT / "results" / "stage7"
+D7 = RESULTS / "stage7"
 C7 = D7 / "stage7c" / "raw"
 BENIGN = "benign"
 COMMON = ["bot", "ddos", "dos_goldeneye", "dos_hulk", "dos_slowloris", "ssh_patator", "webattack"]
@@ -170,6 +173,13 @@
     S.model, _ = load_ftt(D7 / f"seed{seed}" / "ftt.pt", dev)
     for p in S.model.parameters():
         p.requires_grad_(False)
+    S.dev = dev
+    S.seed = seed
+    if not (C7 / f"attr_seed{seed}.npz").exists():
+        # rev2 (E6): new seeds have no Stage 7c attributions or static vectors (clean explanations stay at 3 seeds);
+        # they are used only by A2 / A3 and the faithfulness evaluation, not by A1.
+        S.top = S.bot = S.mass0 = None
+        return S
     ig = np.load(C7 / f"attr_seed{seed}.npz")["ig_zero"][S.pos].astype(np.float32)
     order = ranking(np.abs(ig), np.random.default_rng(c["rng_seed"] + 11))
     S.top = torch.from_numpy(order[:, :c["a2_k"]].copy()).to(dev)
@@ -486,6 +496,7 @@
     cfgmod.DEFAULTS.setdefault("stage7d", {**copy.deepcopy(STAGE4), **copy.deepcopy(STAGE5), **copy.deepcopy(STAGE7D)})
     cfg, overrides = load_config("Stage 7d: Stage 4/5 constrained attacks on LycoS-Unicas-IDS2018.")
     c = cfg["stage7d"]
+    set_seeds(c["seeds"], list(c["seeds"]), "new")             # rev2 (E6): checked before any run folder or GPU work
     out = resolve(c["out_dir"])
     out.mkdir(parents=True, exist_ok=True)
     t_start = time.time()
@@ -515,22 +526,48 @@
         fl = spec17[["feature", "role"]].assign(zero_floor_scale_2017=spec17["zero_floor_scale"].astype(float),
                                                 zero_floor_scale_2018=spec["zero_floor_scale"].astype(float))
         fl["ratio_2018_over_2017"] = fl["zero_floor_scale_2018"] / fl["zero_floor_scale_2017"]
-        fl.to_csv(out / "stage7d_budget_floors.csv", index=False)
-        spec.to_csv(out / "stage7d_constraints_2018_floors.csv", index=False)
+        if c["a1_only"]:
+            # rev2 (E6): the seed-independent files of Stage 7d are not rewritten (results_rev2 copies would shadow the
+            # saved ones); the recomputed floors must equal the saved file
+            sv = pd.read_csv(out / "stage7d_constraints_2018_floors.csv", keep_default_na=False, na_values=[""])
+            if not np.allclose(sv["zero_floor_scale"].astype(float), spec["zero_floor_scale"].astype(float),
+                               rtol=1e-12, atol=0):
+                raise StopRun("recomputed 2018 budget floors differ from the saved stage7d_constraints_2018_floors.csv")
+        else:
+            fl.to_csv(out / "stage7d_budget_floors.csv", index=False)
+            spec.to_csv(out / "stage7d_constraints_2018_floors.csv", index=False)
         tm = a1b_targets(classes, pp.transform(train), train["label_id"].to_numpy())
-        tm.to_csv(out / "stage7d_a1b_targets.csv", index=False)
+        if not c["a1_only"]:
+            tm.to_csv(out / "stage7d_a1b_targets.csv", index=False)
         tmap = dict(zip(tm["class"], tm["target_2018"]))
         log.info(f"A1b targets 2018: {tmap}")
         del train
         # ---- source rows
         pos, counts, viol = source_rows(c, feats, classes, spec)
-        counts.to_csv(out / "stage7d_source_counts.csv", index=False)
-        viol.to_csv(out / "stage7d_source_invariant_violations.csv", index=False)
+        if not c["a1_only"]:
+            counts.to_csv(out / "stage7d_source_counts.csv", index=False)
+            viol.to_csv(out / "stage7d_source_invariant_violations.csv", index=False)
         log.info(f"source rows:\n{counts.to_string(index=False)}")
         small = counts.loc[counts.below_min_rows, "class"].tolist()
         if small:
             log.error(f"STOP CONDITION (class level): fewer than {c['min_rows']} valid source rows for {small}; "
                       "these classes are left out, the others continue")
+        if c["a1_only"]:
+            # rev2 (E6): new seeds use the saved source rows; the recomputed positions must be identical
+            saved_pos = np.load(out / "stage7d_source_positions.npy")
+            if not np.array_equal(saved_pos, pos):
+                raise StopRun("recomputed 2018 source positions differ from the saved stage7d_source_positions.npy")
+            set_seeds(c["seeds"], list(c["seeds"]), "new")
+            for s in c["seeds"]:
+                sdir = out / f"seed{s}"
+                sdir.mkdir(parents=True, exist_ok=True)
+                S = seed_setup7(c, dev, s, pos, spec, floors, tmap)
+                a1_only_seed(S, c, sdir, log, c["a1_eps"])
+                del S
+                torch.cuda.empty_cache()
+            keep_awake(False)
+            finish_run(run_dir, log, {"seeds": c["seeds"], "a1_only": True}, t_start)
+            return
         np.save(out / "stage7d_source_positions.npy", pos)
 
         seeds = c["seeds"]
```

### src/stage7e_defense_2018.py -> src_rev2/stage7e_defense_2018.py

```diff
--- src/stage7e_defense_2018.py
+++ src_rev2/stage7e_defense_2018.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage7e_defense_2018.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 7e: learned defenders D and D_plus against adaptive attackers on LycoS-Unicas-IDS2018 (Stage 6 FINAL and
 # Stage 6e equivalent). Replicates src/stage6d_final.py and src/stage6e_strong.py with no methodological change and
 # no tuning; only the data, checkpoints, class list and source rows change. A7 is skipped on 2018 (as instructed).
@@ -46,20 +47,21 @@
 from scipy.stats import spearmanr
 from sklearn.linear_model import LinearRegression
 
-from src import config as cfgmod
-from src.config import load_config
-from src.preprocess import Preprocessor
-from src.stage3_explain import load_ftt
-from src.stage4_attack import STAGE4
-from src.stage4_constraints import TorchPreprocessor, check_validity, load_spec_csv
-from src.stage5_fullrun import keep_awake, md
-from src.stage6_defense import BENIGN, STAGE6, Baselines, make_rows
-from src.stage6b_defense import STAGE6B, auroc, detector_scores
-from src.stage6c_defense import FEATS_D, STAGE6C, a1_on, feats_np
-from src.stage6d_final import (STAGE6D, LinearDefender, attack_loop, paired_boot, plus_features, single_terms,
+from src_rev2 import config as cfgmod
+from src_rev2.config import load_config
+from src_rev2.preprocess import Preprocessor
+from src_rev2.stage3_explain import load_ftt
+from src_rev2.stage4_attack import STAGE4
+from src_rev2.stage4_constraints import TorchPreprocessor, check_validity, load_spec_csv
+from src_rev2.stage5_fullrun import keep_awake, md
+from src_rev2.stage6_defense import BENIGN, STAGE6, Baselines, make_rows
+from src_rev2.stage6b_defense import STAGE6B, auroc, detector_scores
+from src_rev2.stage6c_defense import FEATS_D, STAGE6C, a1_on, feats_np
+from src_rev2.stage6d_final import (STAGE6D, LinearDefender, attack_loop, paired_boot, plus_features, single_terms,
                                summarise, terms_D)
-from src.stage6e_strong import STAGE6E, paired_union, standin_features, terms_A8, union_eval
-from src.utils import ROOT, finish_run, resolve, start_run
+from src_rev2.stage6e_strong import STAGE6E, paired_union, standin_features, terms_A8, union_eval
+from src_rev2.utils import ROOT, finish_run, resolve, start_run
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
 STAGE7E = {
     "smoke": False,
@@ -68,8 +70,9 @@
     "a8_chunk": 100,
     "max_hours": 5.0,
     "probe_eps": 1.0,
+    "eps": [1.0],                   # rev2 (E9): eps 1 only (DECISIONS_rev2 item 2)
 }
-D7 = ROOT / "results" / "stage7"
+D7 = RESULTS / "stage7"
 C7 = D7 / "stage7c" / "raw"
 S7D = D7 / "stage7d"
 COMMON = ["bot", "ddos", "dos_goldeneye", "dos_hulk", "dos_slowloris", "ssh_patator", "webattack"]
@@ -520,6 +523,7 @@
                                            **copy.deepcopy(STAGE7E)})
     cfg, overrides = load_config("Stage 7e: defenders and adaptive attackers on LycoS-Unicas-IDS2018.")
     c = cfg["stage7e"]
+    set_seeds(c["seeds"], list(c["seeds"]), "new")             # rev2 (E9): checked before any run folder or GPU work
     if c["smoke"]:
         c.update(n_per_class=3, steps=2, val_per_class=5, d_train_neg=2000, n_heldout=3000, n_test_benign=300,
                  n_boot=20, n_val_benign_check=200, out_dir=c["out_dir"] + "_smoke")
@@ -529,7 +533,7 @@
     run_dir, log = start_run("stage7e_defense_2018", cfg, overrides)
     dev = torch.device("cuda")
     keep_awake(True)
-    seeds = c["seeds"]
+    seeds = set_seeds(c["seeds"], list(c["seeds"]), "new")     # rev2 (E9): new seeds only, given explicitly
     try:
         G = load_common7(c, dev)
         log.info(f"{len(G.pos)} test source rows, {len(G.yva)} val source rows; classes {G.classes}")
```

### src/stage9_dplus_ablation.py -> src_rev2/stage9_dplus_ablation.py

```diff
--- src/stage9_dplus_ablation.py
+++ src_rev2/stage9_dplus_ablation.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage9_dplus_ablation.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 9 (Task 19): D_plus ablation, Gate 0 and Stage A+ (non-adaptive), both datasets, 3 seeds, eps 0.5 and 1.0.
 #
 # Plan: handoff/18_ablation_plan.md, with the decisions of Task 19. Nothing existing is modified; every output goes to
@@ -47,18 +48,19 @@
 import pandas as pd
 import torch
 
-from src.stage3_explain import STAGE3, gradient_shap, integrated_gradients, jaccard, load_ftt, occlusion, ranking, \
+from src_rev2.stage3_explain import STAGE3, gradient_shap, integrated_gradients, jaccard, load_ftt, occlusion, ranking, \
     rowwise_spearman
-from src.stage4_constraints import check_validity
-from src.stage6_defense import BENIGN, attention_and_logits, grad_x_input, norm_abs
-from src.stage6b_defense import auroc
-from src.stage6c_defense import FEATS_D, a1_on
-from src.stage6d_final import LinearDefender, attack_loop, paired_boot, plus_features, terms_D
-from src.stage6d_final import load_common as load_common17
-from src.stage7e_defense_2018 import load_common7
-from src.utils import ROOT
+from src_rev2.stage4_constraints import check_validity
+from src_rev2.stage6_defense import BENIGN, attention_and_logits, grad_x_input, norm_abs
+from src_rev2.stage6b_defense import auroc
+from src_rev2.stage6c_defense import FEATS_D, a1_on
+from src_rev2.stage6d_final import LinearDefender, attack_loop, paired_boot, plus_features, terms_D
+from src_rev2.stage6d_final import load_common as load_common17
+from src_rev2.stage7e_defense_2018 import load_common7
+from src_rev2.utils import ROOT
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
-RES = ROOT / "results"
+RES = RESULTS
 OUT = RES / "stage9" / "ablation"
 DS = {
     "2017": {"cfg": RES / "runs" / "20261005-170553_stage6d_final" / "config.json", "key": "stage6d",
@@ -73,7 +75,7 @@
              "bl": RES / "stage7" / "stage7c" / "raw" / "baseline_rows.npz", "chunk": "a6_chunk",
              "sel": RES / "stage7" / "stage7c" / "raw" / "selection.parquet"},
 }
-SEEDS = [0, 1, 2]
+SEEDS = []
 A6N = ["A6_lam1", "A6_lam100", "A6norm_w0.5"]
 ATT = ["A1"] + A6N
 VARIANTS = ["a1", "a1s", "a2", "a2s", "b", "c0", "c1", "c2"]
@@ -101,11 +103,20 @@
         self.f.flush()
 
 
+EPS_LIST = [1.0]          # rev2 (E10): only eps 1 for the revision-2 runs (DECISIONS_rev2 item 2: "A1 eps 1")
+
+
+def seed_tag():
+    # rev2 (E10): year-level files of a run are named by the seeds of that run, so a later seed never skips work
+    return "seeds" + "_".join(map(str, SEEDS))
+
+
 def config(year):
     j = json.loads(DS[year]["cfg"].read_text(encoding="utf-8"))
     c = copy.deepcopy(j["config"][DS[year]["key"]])
     for k in ("gs_background", "gs_n_samples", "gs_stdev"):
         c.setdefault(k, STAGE3[k])
+    c["eps"] = list(EPS_LIST)          # rev2 (E10): the saved configs list eps 0.5 and 1.0
     return c
 
 
@@ -351,7 +362,7 @@
 
 def gs_background(year, dev):
     feats = json.loads(DS[year]["feats"].read_text(encoding="utf-8"))
-    from src.preprocess import Preprocessor
+    from src_rev2.preprocess import Preprocessor
     pp = Preprocessor.load(RES / "stage2" / "preprocess.json" if year == "2017" else RES / "stage7" / "preprocess.json")
     rows = np.load(DS[year]["bl"])["gshap_background_train_rows"]
     train = pd.read_parquet(DS[year]["train"], columns=feats)
@@ -586,7 +597,7 @@
     P = pd.DataFrame(pair_rows)
     T.to_csv(OUT / "summary_detection.csv", index=False)
     P.to_csv(OUT / "summary_paired.csv", index=False)
-    defs = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*/stageA_defenders.csv"))], ignore_index=True)
+    defs = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*/stageA_defenders_*.csv"))], ignore_index=True)
     g = defs.groupby(["year", "eps", "detector"]).agg(val_auroc=("val_auroc", "mean"), val_auroc_lo=("val_auroc", "min"),
                                                        val_auroc_hi=("val_auroc", "max"), n_val_pos=("n_val_pos", "sum"))
     g.reset_index().to_csv(OUT / "summary_defenders.csv", index=False)
@@ -615,34 +626,42 @@
     ap.add_argument("phase", choices=["gate0", "stageA", "summary"])
     ap.add_argument("--years", nargs="+", default=list(DS))
     ap.add_argument("--max-hours", type=float, default=4.0)
+    ap.add_argument("--seeds", nargs="+", type=int, default=[],
+                    help="rev2 (E10): new seeds only (3 to 9), required for gate0 and stageA")
     a = ap.parse_args()
     OUT.mkdir(parents=True, exist_ok=True)
     if a.phase == "summary":
+        set_seeds(SEEDS, a.seeds or None, "any")
         summary()
         return
+    set_seeds(SEEDS, a.seeds, "new")
     log = Log(OUT / f"log_{a.phase}.txt")
     t_start = time.time()
     t_end = t_start + a.max_hours * 3600
     dev = torch.device("cuda")
-    log(f"start {a.phase} {a.years} cap {a.max_hours} h")
+    log(f"start {a.phase} {a.years} seeds {SEEDS} eps {EPS_LIST} cap {a.max_hours} h")
     try:
         for year in a.years:
             ty = time.time()
+            gfile = OUT / year / f"gate0_{seed_tag()}.csv"
             if a.phase == "gate0":
-                if (OUT / year / "gate0.csv").exists():
-                    log(f"{year}: gate0.csv exists, skipped")
+                if gfile.exists():
+                    log(f"{year}: {gfile.name} exists, skipped")
                     continue
                 df = gate0(year, dev, log, t_end)
-                df.to_csv(OUT / year / "gate0.csv", index=False)
+                df.to_csv(gfile, index=False)
                 log(f"{year}: gate 0 {'PASS' if df['pass'].all() else 'FAIL'} ({int((~df['pass']).sum())} failed checks) "
                     f"[{time.time() - ty:.0f} s]")
             else:
-                g = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*/gate0.csv"))], ignore_index=True)
-                if not (len(g) and g["pass"].all() and set(g.year.astype(str)) >= set(a.years)):
-                    raise StopRun("Gate 0 has not passed for every dataset; Stage A not started")
+                g = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("*/gate0_seeds*.csv"))], ignore_index=True)
+                g = g[g.seed.isin(SEEDS)]
+                need = {(str(y), s) for y in a.years for s in SEEDS}
+                have = set(zip(g.year.astype(str), g.seed))
+                if not (len(g) and g["pass"].all() and have >= need):
+                    raise StopRun("Gate 0 has not passed for every dataset and seed of this run; Stage A not started")
                 ag, dfs = stage_a(year, dev, log, t_end)
-                ag.to_csv(OUT / year / "a6_rerun_agreement.csv", index=False)
-                dfs.to_csv(OUT / year / "stageA_defenders.csv", index=False)
+                ag.to_csv(OUT / year / f"a6_rerun_agreement_{seed_tag()}.csv", index=False)
+                dfs.to_csv(OUT / year / f"stageA_defenders_{seed_tag()}.csv", index=False)
                 log(f"{year}: stage A done [{time.time() - ty:.0f} s]")
     except StopRun as e:
         log(f"STOPPED: {e}")
```

### src/stage9b_dplus_adaptive.py -> src_rev2/stage9b_dplus_adaptive.py

```diff
--- src/stage9b_dplus_adaptive.py
+++ src_rev2/stage9b_dplus_adaptive.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage9b_dplus_adaptive.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 9b (Task 33): Stage B of the D_plus ablation, adaptive attackers against the controls, both datasets, eps 1.
 #
 # Plan: handoff/32_restructure_plan.md (section 4); decisions and the pre-registered rule: handoff/33_decisions.md.
@@ -36,6 +37,7 @@
 #   .venv\Scripts\python.exe -m src.stage9b_dplus_adaptive {standin_quality,pilot,smoke,attack,summary} [--controls ...]
 import argparse
 import pickle
+import os  # rev2 (E11)
 import sys
 import time
 import zlib
@@ -46,21 +48,22 @@
 from scipy.stats import spearmanr
 from sklearn.linear_model import LinearRegression
 
-from src.stage4_constraints import derive
-from src.stage6_defense import BENIGN
-from src.stage6b_defense import auroc
-from src.stage6c_defense import FEATS_D, feats_torch
-from src.stage6d_final import LinearDefender, attack_chunk, paired_boot, plus_features, sub_rows
-from src.stage6d_final import load_common as load_common17
-from src.stage6_defense import make_rows
-from src.stage6e_strong import cosine, ig_steps, soft_jaccard, soft_spearman
-from src.stage7e_defense_2018 import load_common7
-from src.stage9_dplus_ablation import COMMON, DS, OUT as OUT9, SEEDS, TOL, VARIANTS, Log, StopRun, check_valid, \
+from src_rev2.stage4_constraints import derive
+from src_rev2.stage6_defense import BENIGN
+from src_rev2.stage6b_defense import auroc
+from src_rev2.stage6c_defense import FEATS_D, feats_torch
+from src_rev2.stage6d_final import LinearDefender, attack_chunk, paired_boot, plus_features, sub_rows
+from src_rev2.stage6d_final import load_common as load_common17
+from src_rev2.stage6_defense import make_rows
+from src_rev2.stage6e_strong import cosine, ig_steps, soft_jaccard, soft_spearman
+from src_rev2.stage7e_defense_2018 import load_common7
+from src_rev2.stage9_dplus_ablation import COMMON, DS, OUT as OUT9, SEEDS, TOL, VARIANTS, Log, StopRun, check_valid, \
     config, cons12_chunked, derangement, gs_background, keep_pos, load_defs, load_model, load_set, stats12, \
     variant_features, vectors, vectors_b
-from src.utils import ROOT
+from src_rev2.utils import ROOT
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
-RES = ROOT / "results"
+RES = RESULTS
 OUT = RES / "stage9" / "adaptive"
 OUT_SMOKE = RES / "stage9" / "adaptive_smoke"
 EPS = 1.0
@@ -82,8 +85,47 @@
     return c
 
 
+RANK_RANGE = None      # rev2 (E11): (lo, hi) for the second random draw of source rows (DECISIONS_rev2 item 5)
+
+
+def draw2_positions(year, lo, hi):
+    # rev2 (E11): positions in the saved selection of the second draw: attack classes, lo <= rank_in_class < hi, in the
+    # order of the first draw (label, then rank). 2018 also applies the two exclusions of the 2018 source-row rule of
+    # src/stage7d_attack_2018.py: near-duplicate DoS Slowloris rows, and rows already used by the first draw (the first
+    # 2018 draw took the first 150 non-flagged Slowloris rows, whose ranks reach beyond 150).
+    sel = pd.read_parquet(DS[year]["sel"])
+    rank, lab = sel["rank_in_class"].to_numpy(), sel["label_id"].to_numpy()
+    cand = (sel["class"] != "benign").to_numpy() & (rank >= lo) & (rank < hi)
+    if year == "2017":
+        used = np.flatnonzero((sel["class"] != "benign").to_numpy() & (rank < 150))
+    else:
+        used = np.load(RESULTS / "stage7" / "stage7d" / "stage7d_source_positions.npy")
+        nd = sel["neardup_lt_1e-3"].to_numpy().astype(bool)
+        cand &= ~((sel["class"] == "dos_slowloris").to_numpy() & nd)
+    cand &= ~np.isin(np.arange(len(sel)), used)
+    pos = np.flatnonzero(cand)
+    return pos[np.lexsort((rank[pos], lab[pos]))]
+
+
+def apply_rank_range(G, year, lo, hi, dev):
+    # rev2 (E11): replace the test source rows of G (built by load_common17 / load_common7) by the second draw.
+    sel = pd.read_parquet(DS[year]["sel"])
+    pos = draw2_positions(year, lo, hi)
+    test = pd.read_parquet(DS[year]["train"].parent / "test.parquet", columns=G.feats + ["label_id"])
+    G.pos = pos
+    G.Rte = test.iloc[sel["test_row"].to_numpy()[pos]][G.feats].to_numpy(np.float64).copy()
+    G.yte = sel["label_id"].to_numpy()[pos].astype(np.int64)
+    assert (test["label_id"].to_numpy()[sel["test_row"].to_numpy()[pos]] == G.yte).all()
+    del test
+    G.Ste = make_rows(G.Rte, G.yte, G.classes, G.feats, G.spec, G.floors, G.tp, dev)
+    G.rank_range = (lo, hi)
+    return G
+
+
 def load_G(year, c, dev):
     G = load_common17(c, dev) if year == "2017" else load_common7(c, dev)
+    if RANK_RANGE is not None:
+        G = apply_rank_range(G, year, RANK_RANGE[0], RANK_RANGE[1], dev)
     assert set(COMMON) <= set(G.classes), G.classes
     G.common = np.flatnonzero(np.isin(np.array(G.classes)[G.yte], COMMON))    # indices into G.pos (Stage A order)
     G.Sc = make_rows(G.Rte[G.common], G.yte[G.common], G.classes, G.feats, G.spec, G.floors, G.tp, dev)
@@ -585,45 +627,98 @@
 
 # ---------------------------------------------------------------- main
 
+def bpilot(year, dev, log, wd, chunk, rows_per_class, steps=5):
+    # rev2 (E11): full-size memory pilot of the control b subset attack (DECISIONS_rev2 item 6): all subset rows of
+    # seed 0, lambda 1, `steps` PGD steps at the given chunk, then the true-feature scoring of the rows; go only if the
+    # shared GPU memory stays below 0.5 GB and torch max reserved below 6.5 GB (the A8x / A6x pilot limits).
+    from src_rev2.stage9c_a8x import shared_usage_gb
+    c = cfg(year)
+    G = load_G(year, c, dev)
+    gs_bg = gs_background(year, dev)
+    s = 0
+    model = load_model(year, s, dev)
+    dets = load_detectors(year, s, dev)
+    K = consts_for(year, s, G, model, c, dev)
+    yc = G.yte[G.common]
+    rows = np.concatenate([np.flatnonzero(yc == k)[:rows_per_class] for k in np.unique(yc)])
+    torch.cuda.empty_cache()
+    torch.cuda.reset_peak_memory_stats()
+    wd.phase = f"bpilot {year} attack"
+    sh0 = shared_usage_gb()
+    t0 = time.time()
+    X, z = run_attack("b", model, G.Sc, rows, G, dict(c, steps=steps, restarts=0), dets["b"], K, gs_bg, 1.0, None,
+                      attack_seed("b", s, "lam1"), chunk, dev)
+    torch.cuda.synchronize()
+    ta = time.time() - t0
+    sh_a = shared_usage_gb()
+    check_valid(X, G.Sc.R[rows], G, EPS, make_rows(G.Sc.R[rows], G.Sc.y_np[rows], G.classes, G.feats, G.spec,
+                                                     G.floors, G.tp, dev), f"bpilot {year}")
+    wd.phase = f"bpilot {year} scoring"
+    t1 = time.time()
+    V = vectors(model, z, G.base, c)
+    V.update(vectors_b(model, z, V["pred"], c, gs_bg, c["rng_seed"] + 9900))
+    torch.cuda.synchronize()
+    ts = time.time() - t1
+    sh_s = shared_usage_gb()
+    res = torch.cuda.max_memory_reserved() / 2 ** 30
+    shared_max = max(x for x in (sh0, sh_a, sh_s, wd.max_shared) if x == x)
+    per_run = ta / (steps + 1) * (c["steps"] + 1) * (1 + c["restarts"]) + ts
+    rec = {"year": year, "rows": len(rows), "chunk": chunk, "steps": steps, "attack_s": ta, "scoring_s": ts,
+           "max_reserved_gb": res, "max_allocated_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
+           "shared_gb_max": shared_max, "est_min_per_run": per_run / 60,
+           "est_hours_9_runs": per_run * len(SETTINGS) * 3 / 3600,
+           "pass_shared": shared_max < 0.5, "pass_reserved": res < 6.5}
+    log(f"{year} bpilot: {rec}")
+    return rec
+
+
 def main():
+    # rev2 (E11): only the control b subset (bpilot, attack) and the summary are used in revision 2. Seeds 0 to 2,
+    # output folder results_rev2/stage9/adaptive_<out-tag>/, chunk given explicitly (no chunk from an old pilot file).
+    global RANK_RANGE
     ap = argparse.ArgumentParser()
-    ap.add_argument("phase", choices=["gate0b", "standin_quality", "pilot", "attack", "summary", "smoke"])
+    ap.add_argument("phase", choices=["bpilot", "attack", "summary"])
     ap.add_argument("--years", nargs="+", default=list(DS))
-    ap.add_argument("--controls", nargs="+", default=CONTROLS)
-    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
+    ap.add_argument("--controls", nargs="+", default=["b"])
+    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
     ap.add_argument("--max-hours", type=float, default=4.0)
+    ap.add_argument("--out-tag", default="bsubset", help="output folder results_rev2/stage9/adaptive_<out-tag>")
+    ap.add_argument("--rows-per-class", type=int, default=50, help="first n rows per class of the saved random order")
+    ap.add_argument("--chunk", type=int, default=None, help="rows per attack chunk (required for bpilot and attack)")
     a = ap.parse_args()
-    root = OUT_SMOKE if a.phase == "smoke" else OUT
+    seeds = set_seeds([], a.seeds, "old")
+    root = RES / "stage9" / f"adaptive_{a.out_tag}"
     root.mkdir(parents=True, exist_ok=True)
     log = Log(root / f"log_{a.phase}.txt")
-    t_end = time.time() + a.max_hours * 3600
-    dev = torch.device("cuda")
-    log(f"start {a.phase} years {a.years} controls {a.controls} seeds {a.seeds} cap {a.max_hours} h")
+    log(f"start {a.phase} years {a.years} controls {a.controls} seeds {seeds} rows/class {a.rows_per_class} "
+        f"chunk {a.chunk} cap {a.max_hours} h pid {os.getpid()}")
     t0 = time.time()
     try:
         if a.phase == "summary":
-            summary(OUT, a.controls, a.seeds, log)
-        for year in a.years:
-            (OUT / year).mkdir(parents=True, exist_ok=True)
-            if a.phase == "gate0b":
-                df = gate0b(year, dev, log)
-                log(f"{year}: gate0b PASS ({len(df)} checks, max threshold diff "
-                    f"{df[df.check.str.startswith('threshold')].value.max():.1e})")
-            elif a.phase == "standin_quality":
-                df = standin_quality(year, dev, log, a.seeds)
-                df.to_csv(OUT / year / "standin_quality.csv", index=False)
-            elif a.phase == "pilot":
-                df = pilot(year, dev, log, a.controls)
-                df.to_csv(OUT / year / "pilot.csv", index=False)
-            elif a.phase == "smoke":
-                attack(year, dev, log, t_end, a.controls, [0], OUT_SMOKE, rows_per_class=20, steps=2)
-            elif a.phase == "attack":
-                pl = OUT / year / "pilot.csv"
-                chunks = pd.read_csv(pl).dropna(subset=["chunk"]).set_index("control")["chunk"].astype(int).to_dict() \
-                    if pl.exists() else None
-                attack(year, dev, log, t_end, a.controls, a.seeds, OUT, chunks=chunks)
-        if a.phase == "smoke":
-            summary(OUT_SMOKE, a.controls, [0], log)
+            summary(root, a.controls, seeds, log)
+        else:
+            if a.chunk is None:
+                raise StopRun("--chunk is required (decided chunk 25, fallback 10)")
+            from src_rev2.stage9c_a8x import Watchdog
+            dev = torch.device("cuda")
+            wd = Watchdog(log, root / "memlog.csv", every=10 if a.phase == "bpilot" else 60)
+            wd.phase = a.phase
+            wd.start()
+            t_end = time.time() + a.max_hours * 3600
+            for year in a.years:
+                (root / year).mkdir(parents=True, exist_ok=True)
+                if a.phase == "bpilot":
+                    rec = bpilot(year, dev, log, wd, a.chunk, a.rows_per_class)
+                    pd.DataFrame([rec]).to_csv(root / year / f"bpilot_chunk{a.chunk}.csv", index=False)
+                    if not (rec["pass_shared"] and rec["pass_reserved"]):
+                        raise StopRun(f"bpilot memory limits failed on {year} at chunk {a.chunk}: shared max "
+                                      f"{rec['shared_gb_max']:.2f} GB, reserved {rec['max_reserved_gb']:.2f} GB")
+                else:
+                    ok = root / year / f"bpilot_chunk{a.chunk}.csv"
+                    if not ok.exists() or not pd.read_csv(ok)[["pass_shared", "pass_reserved"]].all(axis=None):
+                        raise StopRun(f"no passed bpilot at chunk {a.chunk} for {year} ({ok.name})")
+                    attack(year, dev, log, t_end, a.controls, seeds, root, rows_per_class=a.rows_per_class,
+                           chunks={k: a.chunk for k in a.controls})
     except StopRun as e:
         log(f"STOPPED: {e}")
         print(f"STOPPED: {e}")
```

### src/stage9c_a8x.py -> src_rev2/stage9c_a8x.py

```diff
--- src/stage9c_a8x.py
+++ src_rev2/stage9c_a8x.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage9c_a8x.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 9c (Task 37): A8x, an exact-objective adaptive attacker on D_plus, both datasets, eps 1.
 #
 # Decisions and the outcome rule: handoff/36_decisions_A8x.md (written before this file). Nothing existing is modified;
@@ -42,19 +43,22 @@
 import pandas as pd
 import torch
 
-from src.stage3_explain import integrated_gradients
-from src.stage4_attack import rollout_cls
-from src.stage4_constraints import derive, make_context, project
-from src.stage6_defense import BENIGN, make_rows, norm_abs
-from src.stage6c_defense import FEATS_D, feats_torch
-from src.stage6d_final import LinearDefender, paired_boot, plus_features, sub_rows  # noqa: F401  (pickles)
-from src.stage6e_strong import cosine, ig_steps, soft_jaccard, soft_spearman, standin_features, terms_A8
-from src.stage9_dplus_ablation import OUT as OUT9, SEEDS, Log, StopRun, check_valid, cons12, keep_pos, load_defs, \
+from src_rev2.stage3_explain import integrated_gradients
+from src_rev2.stage4_attack import rollout_cls
+from src_rev2.stage4_constraints import derive, make_context, project
+from src_rev2.stage6_defense import BENIGN, make_rows, norm_abs
+from src_rev2.stage6c_defense import FEATS_D, feats_torch
+from src_rev2.stage6d_final import LinearDefender, paired_boot, plus_features, sub_rows  # noqa: F401  (pickles)
+from src_rev2.stage6e_strong import cosine, ig_steps, soft_jaccard, soft_spearman, standin_features, terms_A8
+from src_rev2.stage9_dplus_ablation import OUT as OUT9, SEEDS, Log, StopRun, check_valid, cons12, keep_pos, load_defs, \
     load_model, load_set, vectors
-from src.stage9b_dplus_adaptive import A6N, A8N, A8_DIR, EPS, OUT as OUT9B, SETTINGS, boot_diff, cfg, load_G, union_ind
-from src.utils import ROOT
+from src_rev2.stage9b_dplus_adaptive import A6N, A8N, A8_DIR, EPS, OUT as OUT9B, SETTINGS, boot_diff, cfg, load_G, union_ind
+from src_rev2.utils import ROOT
+from src_rev2.rows_rev2 import base_rows_any  # rev2 (E12)
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
+RES9 = RESULTS  # rev2 (E12)
 
-OUT = ROOT / "results" / "stage9" / "a8x"
+OUT = RESULTS / "stage9" / "a8x"
 YEARS = ["2017", "2018"]
 A8XN = [f"A8x_{t}" for t, _, _ in SETTINGS]
 CHUNK = 50
@@ -433,8 +437,8 @@
     S = G.Sc
     pos = G.pos[G.common]
     cls_names = [G.classes[k] for k in G.yte[G.common]]
-    for tag, lam, nw in SETTINGS:
-        for s in SEEDS:
+    for s in SEEDS:                    # rev2 (E12): seed by seed in the fixed order, the 3 settings inside
+        for tag, lam, nw in SETTINGS:
             sdir = OUT / year / f"seed{s}"
             sdir.mkdir(parents=True, exist_ok=True)
             name = f"A8x_{tag}"
@@ -459,8 +463,8 @@
                 f"{torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB]")
             del model
             torch.cuda.empty_cache()
-            if year == "2017" and tag == "lam1" and s == SEEDS[-1]:
-                interim(log)
+            # rev2 (E12): the interim D_plus minus D line of the original is not computed (no look at the
+            # comparison before every pre-registered seed has finished; handoff/51_review2_plan.md section 9)
             if time.time() > t_end:
                 raise StopRun("runtime cap reached")
 
@@ -473,7 +477,7 @@
         R = []
         for s in SEEDS:
             sdir = OUT / year / f"seed{s}"
-            base = pd.read_parquet(OUT9B / year / f"seed{s}" / "rows_base.parquet")
+            base = base_rows_any(year, s)          # rev2 (E12)
             R.append(base)
             R += [pd.read_parquet(sdir / f"rows_{n}.parquet") for n in A8XN if (sdir / f"rows_{n}.parquet").exists()]
             for nm in A8N:
@@ -522,15 +526,31 @@
 # ---------------------------------------------------------------- main
 
 def main():
+    # rev2 (E12): --seeds (attack: new seeds 3 to 9 into results_rev2/stage9/a8x/, or with --rank-range seeds 0 to 2
+    # into results_rev2/stage9/a8x_draw2/); sanity and pilot stay on seed 0 as in the original.
+    global OUT
     ap = argparse.ArgumentParser()
     ap.add_argument("phase", choices=["sanity", "pilot", "attack", "summary"])
     ap.add_argument("--years", nargs="+", default=YEARS)
     ap.add_argument("--max-hours", type=float, default=5.0)
+    ap.add_argument("--seeds", nargs="+", type=int, default=None)
+    ap.add_argument("--rank-range", nargs=2, type=int, default=None, metavar=("LO", "HI"),
+                    help="second draw: source rows with LO <= rank_in_class < HI (DECISIONS_rev2 item 5: 150 300)")
     a = ap.parse_args()
+    if a.rank_range is not None:
+        import src_rev2.stage9b_dplus_adaptive as m9b
+        m9b.RANK_RANGE = tuple(a.rank_range)
+        OUT = RES9 / "stage9" / f"a8x_draw2_r{a.rank_range[0]}_{a.rank_range[1]}"
+        set_seeds(SEEDS, a.seeds, "old")
+    elif a.phase == "attack":
+        set_seeds(SEEDS, a.seeds, "new")
+    else:
+        set_seeds(SEEDS, a.seeds, "any")
     OUT.mkdir(parents=True, exist_ok=True)
     log = Log(OUT / f"log_{a.phase}.txt")
     t_end = time.time() + a.max_hours * 3600
-    log(f"start {a.phase} years {a.years} chunk {CHUNK} cap {a.max_hours} h pid {os.getpid()}")
+    log(f"start {a.phase} years {a.years} seeds {SEEDS} rank_range {a.rank_range} chunk {CHUNK} cap {a.max_hours} h "
+        f"pid {os.getpid()}")
     t0 = time.time()
     try:
         if a.phase == "summary":
```

### src/stage9d_a6x.py -> src_rev2/stage9d_a6x.py

```diff
--- src/stage9d_a6x.py
+++ src_rev2/stage9d_a6x.py
@@ -1,3 +1,4 @@
+# src_rev2 copy (Task 55) of src/stage9d_a6x.py; every change is listed in results_rev2/CHANGES_src_rev2.md.
 # Stage 9d (Task 40): A6x, the A6 attacker on D with per-step selection by the true D score, both datasets, eps 1;
 # plus two CPU analyses of the saved rows (A8x rows against D; controls minus D_plus under A8x).
 #
@@ -34,17 +35,20 @@
 import pandas as pd
 import torch
 
-from src.stage4_constraints import make_context, project
-from src.stage6_defense import BENIGN
-from src.stage6c_defense import FEATS_D, feats_torch
-from src.stage6d_final import LinearDefender, sub_rows, terms_D  # noqa: F401  (pickles)
-from src.stage9_dplus_ablation import OUT as OUT9, SEEDS, Log, StopRun, check_valid, keep_pos, load_defs, load_model, \
+from src_rev2.stage4_constraints import make_context, project
+from src_rev2.stage6_defense import BENIGN
+from src_rev2.stage6c_defense import FEATS_D, feats_torch
+from src_rev2.stage6d_final import LinearDefender, sub_rows, terms_D  # noqa: F401  (pickles)
+from src_rev2.stage9_dplus_ablation import OUT as OUT9, SEEDS, Log, StopRun, check_valid, keep_pos, load_defs, load_model, \
     load_set
-from src.stage9b_dplus_adaptive import A6N, EPS, OUT as OUT9B, SETTINGS, boot_diff, cfg, load_G, union_ind
-from src.stage9c_a8x import OUT as OUT8X, Watchdog, score_rows, shared_usage_gb
-from src.utils import ROOT
+from src_rev2.stage9b_dplus_adaptive import A6N, EPS, OUT as OUT9B, SETTINGS, boot_diff, cfg, load_G, union_ind
+from src_rev2.stage9c_a8x import OUT as OUT8X, Watchdog, score_rows, shared_usage_gb
+from src_rev2.utils import ROOT
+from src_rev2.rows_rev2 import base_rows_any  # rev2 (E13)
+from src_rev2.stage6c_defense import a1_on  # rev2 (E13)
+from src_rev2.rev2paths import RESULTS, set_seeds  # rev2 (M4): path overlay and write guard
 
-OUT = ROOT / "results" / "stage9" / "a6x"
+OUT = RESULTS / "stage9" / "a6x"
 YEARS = ["2017", "2018"]
 A6XN = [f"A6x_{t}" for t, _, _ in SETTINGS]
 A8XN = [f"A8x_{t}" for t, _, _ in SETTINGS]
@@ -139,6 +143,52 @@
     return np.concatenate(xs), torch.cat(zs), np.concatenate(ss)
 
 
+# ---------------------------------------------------------------- rev2 (E13): base rows of the second draw
+
+def draw2_base(year, dev, log, t_end, wd):
+    # Second draw (DECISIONS_rev2 item 5), seeds 0 to 2, saved D and D_plus (detectors and thresholds unchanged):
+    # A1 on the new source rows (stage6c.a1_on, the A1 objective and PGD of Stage 5, generator seed
+    # rng_seed + 7100 + 100 + 10 s + 50000) and A6 x 3 (Stage A key, select="A6", the A6 attack seeds), scored with the
+    # true D and D_plus features (stage9c score_rows), common classes only. Files rows_A1.parquet, rows_A6_*.parquet.
+    c = cfg(year)
+    G = load_G(year, c, dev)
+    pos = G.pos[G.common]
+    cls_names = [G.classes[k] for k in G.yte[G.common]]
+    ci = torch.as_tensor(G.common, device=dev)
+    for s in SEEDS:
+        sdir = OUT / year / f"seed{s}"
+        sdir.mkdir(parents=True, exist_ok=True)
+        model = load_model(year, s, dev)
+        DEF = load_defs(year, s, EPS, dev)
+        jobs = [("A1", None)] + [(n6, st) for n6, st in zip(A6N, SETTINGS)]
+        for name, st in jobs:
+            p = sdir / f"rows_{name}.parquet"
+            if p.exists():
+                continue
+            wd.phase = f"{year} seed {s} draw2 {name}"
+            t0 = time.time()
+            if st is None:
+                X, z = a1_on(model, G.Ste, G.tp, EPS, c, dev, c["rng_seed"] + 7100 + int(EPS * 100) + 10 * s + 50000)
+                s_sel = np.full(len(X), np.nan)
+            else:
+                _, lam, nw = st
+                X, z, s_sel = run_6x(model, G, c, DEF["D"], lam, nw, s, name, dev, select="A6")
+            check_valid(X, G.Rte, G, EPS, G.Ste, f"{year} seed {s} draw2 {name}")
+            X, z, s_sel = X[G.common], z[ci], s_sel[G.common]
+            ta = time.time() - t0
+            df = score_rows(model, z, G, c, DEF, {"seed": s, "eps": EPS, "attack": name, "pos": pos,
+                                                   "class": cls_names, "valid": True, "score_D_sel": s_sel})
+            df["seconds_attack"], df["seconds_total"] = ta, time.time() - t0
+            np.savez_compressed(sdir / f"X_{name}.npz", X=X, pos=pos)
+            df.to_parquet(p, index=False)
+            log(f"{year} seed {s} draw2 {name}: rows {len(df)}, success {df.flipped.mean():.3f} "
+                f"[attack {ta:.0f} s, total {time.time() - t0:.0f} s]")
+            if time.time() > t_end:
+                raise StopRun("runtime cap reached")
+        del model
+        torch.cuda.empty_cache()
+
+
 # ---------------------------------------------------------------- sanity checks
 
 def sanity(year, dev, log):
@@ -261,8 +311,8 @@
     rows = np.arange(len(G.common))
     pos = G.pos[G.common]
     cls_names = [G.classes[k] for k in G.yte[G.common]]
-    for (tag, lam, nw), name in zip(SETTINGS, A6XN):
-        for s in SEEDS:
+    for s in SEEDS:                    # rev2 (E13): seed by seed in the fixed order, the 3 settings inside
+        for (tag, lam, nw), name in zip(SETTINGS, A6XN):
             sdir = OUT / year / f"seed{s}"
             sdir.mkdir(parents=True, exist_ok=True)
             p = sdir / f"rows_{name}.parquet"
@@ -296,7 +346,7 @@
 # ---------------------------------------------------------------- CPU: rows and unions
 
 def base_rows(year, s):
-    return pd.read_parquet(OUT9B / year / f"seed{s}" / "rows_base.parquet")
+    return base_rows_any(year, s)          # rev2 (E13): rows_base, or the Stage 9 scores for new seeds
 
 
 def a8x_rows(year, s):
@@ -397,15 +447,33 @@
 # ---------------------------------------------------------------- main
 
 def main():
+    # rev2 (E13): --seeds (attack: new seeds into results_rev2/stage9/a6x/; with --rank-range: seeds 0 to 2 into
+    # results_rev2/stage9/a6x_draw2_r<lo>_<hi>/, phases draw2_base and attack); sanity and pilot on seed 0.
+    global OUT
     ap = argparse.ArgumentParser()
-    ap.add_argument("phase", choices=["extra", "sanity", "pilot", "attack", "summary"])
+    ap.add_argument("phase", choices=["extra", "sanity", "pilot", "attack", "summary", "draw2_base"])
     ap.add_argument("--years", nargs="+", default=YEARS)
     ap.add_argument("--max-hours", type=float, default=3.0)
+    ap.add_argument("--seeds", nargs="+", type=int, default=None)
+    ap.add_argument("--rank-range", nargs=2, type=int, default=None, metavar=("LO", "HI"),
+                    help="second draw: source rows with LO <= rank_in_class < HI (DECISIONS_rev2 item 5: 150 300)")
     a = ap.parse_args()
+    if a.rank_range is not None:
+        import src_rev2.stage9b_dplus_adaptive as m9b
+        m9b.RANK_RANGE = tuple(a.rank_range)
+        OUT = RESULTS / "stage9" / f"a6x_draw2_r{a.rank_range[0]}_{a.rank_range[1]}"
+        set_seeds(SEEDS, a.seeds, "old")
+    elif a.phase == "draw2_base":
+        raise SystemExit("draw2_base needs --rank-range")
+    elif a.phase == "attack":
+        set_seeds(SEEDS, a.seeds, "new")
+    else:
+        set_seeds(SEEDS, a.seeds, "any")
     OUT.mkdir(parents=True, exist_ok=True)
     log = Log(OUT / f"log_{a.phase}.txt")
     t_end = time.time() + a.max_hours * 3600
-    log(f"start {a.phase} years {a.years} chunk {CHUNK} cap {a.max_hours} h pid {os.getpid()}")
+    log(f"start {a.phase} years {a.years} seeds {SEEDS} rank_range {a.rank_range} chunk {CHUNK} cap {a.max_hours} h "
+        f"pid {os.getpid()}")
     t0 = time.time()
     try:
         if a.phase == "extra":
@@ -425,6 +493,8 @@
                     pilot(year, dev, log, wd)
                 elif a.phase == "attack":
                     attack(year, dev, log, t_end, wd)
+                elif a.phase == "draw2_base":
+                    draw2_base(year, dev, log, t_end, wd)
     except StopRun as e:
         log(f"STOPPED: {e}")
         print(f"STOPPED: {e}")
```

## E14 (Task 56, 2026-12-01): AMENDMENT_1_rev2, second draw, 2018 DoS Slowloris

- results_rev2\AMENDMENT_1_rev2.md (md5 7825190685c1b896a24f33454ce57a2e, read-only) was written before this change and before any second-draw run.
- stage9b_dplus_adaptive.py: new flag DRAW2_AMENDMENT_1 = True; in draw2_positions, 2018 DoS Slowloris takes the next (hi - lo) = 150 non-flagged rows after the first draw in rank_in_class order (116 available) instead of 150 <= rank < 300. All other classes and 2017 are unchanged.
- stage9c_a8x.py, stage9d_a6x.py: one log line naming the amendment when --rank-range is given (the rows come from stage9b load_G).
- CPU check (Task 56): 2018 Slowloris 16 -> 116 rows (ranks 279 to 496), none near-duplicate, 0 overlap with the first draw; Bot, DDoS, GoldenEye, Hulk and SSH-Patator unchanged (identical rows); 2017 identical; loader (load_G on the CPU) 866 rows, all valid at eps 0.

### src_rev2/stage9b_dplus_adaptive.py (E14)

```diff
--- src_rev2/stage9b_dplus_adaptive.py (before E14)
+++ src_rev2/stage9b_dplus_adaptive.py
@@ -86,6 +86,7 @@
 
 
 RANK_RANGE = None      # rev2 (E11): (lo, hi) for the second random draw of source rows (DECISIONS_rev2 item 5)
+DRAW2_AMENDMENT_1 = True   # rev2 (E14): results_rev2/AMENDMENT_1_rev2.md (2018 DoS Slowloris rule of the second draw)
 
 
 def draw2_positions(year, lo, hi):
@@ -103,6 +104,14 @@
         nd = sel["neardup_lt_1e-3"].to_numpy().astype(bool)
         cand &= ~((sel["class"] == "dos_slowloris").to_numpy() & nd)
     cand &= ~np.isin(np.arange(len(sel)), used)
+    if year == "2018" and DRAW2_AMENDMENT_1:
+        # rev2 (E14, results_rev2/AMENDMENT_1_rev2.md): 2018 DoS Slowloris takes the next (hi - lo) non-flagged rows
+        # after the first draw in the saved random order, instead of lo <= rank < hi (which leaves only 16 rows).
+        slow = (sel["class"] == "dos_slowloris").to_numpy()
+        cand &= ~slow
+        s_ok = np.flatnonzero(slow & ~nd & ~np.isin(np.arange(len(sel)), used))
+        s_ok = s_ok[np.argsort(rank[s_ok], kind="stable")][:hi - lo]
+        cand[s_ok] = True
     pos = np.flatnonzero(cand)
     return pos[np.lexsort((rank[pos], lab[pos]))]
 
```

### src_rev2/stage9c_a8x.py (E14)

```diff
--- src_rev2/stage9c_a8x.py (before E14)
+++ src_rev2/stage9c_a8x.py
@@ -551,6 +551,9 @@
     t_end = time.time() + a.max_hours * 3600
     log(f"start {a.phase} years {a.years} seeds {SEEDS} rank_range {a.rank_range} chunk {CHUNK} cap {a.max_hours} h "
         f"pid {os.getpid()}")
+    if a.rank_range is not None:          # rev2 (E14)
+        log("second draw: 2018 DoS Slowloris rule of results_rev2/AMENDMENT_1_rev2.md "
+            f"(stage9b DRAW2_AMENDMENT_1 = {m9b.DRAW2_AMENDMENT_1})")
     t0 = time.time()
     try:
         if a.phase == "summary":
```

### src_rev2/stage9d_a6x.py (E14)

```diff
--- src_rev2/stage9d_a6x.py (before E14)
+++ src_rev2/stage9d_a6x.py
@@ -474,6 +474,9 @@
     t_end = time.time() + a.max_hours * 3600
     log(f"start {a.phase} years {a.years} seeds {SEEDS} rank_range {a.rank_range} chunk {CHUNK} cap {a.max_hours} h "
         f"pid {os.getpid()}")
+    if a.rank_range is not None:          # rev2 (E14)
+        log("second draw: 2018 DoS Slowloris rule of results_rev2/AMENDMENT_1_rev2.md "
+            f"(stage9b DRAW2_AMENDMENT_1 = {m9b.DRAW2_AMENDMENT_1})")
     t0 = time.time()
     try:
         if a.phase == "extra":
```


## E15 (Task 56, 2026-12-01): master runner and detached launcher (new files, no change to existing copies)

- src_rev2\run_all_rev2.ps1 (new): master runner in the fixed order seed 3 to 9, draw2, bsubset chunk 25 (fallback
  chunk 10 once if the chunk-25 bpilot fails); refuses to run unless DECISIONS_rev2.md has md5
  9cae6f49972a81a7c9acc9bb0ca95ebb; no step starts at or after 2026-12-08 18:00; up to 3 attempts per step, then
  STOPPED.txt; done markers in results_rev2\steps; STATUS.txt; RUNNER.lock; SetThreadExecutionState
  (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) on the runner thread; -DryRun and -FakeNow for tests.
- src_rev2\launch_rev2.ps1 (new): detached launch through a short-lived intermediate PowerShell (Start-Process twice),
  cmd.exe appends stdout and stderr to results_rev2\run_all.log; launch time and cmd.exe pid in results_rev2\launches.csv.
- src_rev2\run_rev2.ps1 unchanged. Its check step (run in Task 56 before the launch) passed without any fix.

## E16 (Task 56, 2026-12-01, while seed 3 was training): stage2_train never retrains a finished seed

- Found after the launch: run_rev2.ps1 -Step seed starts with stage2_train, which (unlike every later command of the
  step) had no resume rule. A relaunch in the middle of a seed step would have retrained the seed and overwritten
  results_rev2\stage2\ftt_seed{s}.pt after the detectors and attacks of that seed were built on it.
- Fix: rev2_seed_trained(seed, ckpt) is True if the checkpoint exists AND either the marker
  ftt_seed{s}.rev2_done.json (written after the seed's evaluation) exists, or results_rev2\run_times.csv has an
  exit-0 line of exactly 'src_rev2.stage2_train --set stage2.ftt.seeds=[s]' (seed 3 was started before E16 and
  writes no marker). Then the seed is skipped. A checkpoint alone is not enough (written at every improved epoch).
- The running seed 3 process had already loaded the old code; E16 applies from the next stage2_train call.
- CPU check: checkpoint + exit-0 line -> skip; checkpoint + exit-1 line -> train; no checkpoint -> train; marker -> skip.

### src_rev2/stage2_train.py (E16)

```diff
--- src_rev2/stage2_train.py (before E16)
+++ src_rev2/stage2_train.py
@@ -232,6 +232,24 @@
     return pd.DataFrame(rows), cm, imp
 
 
+def rev2_seed_trained(seed, ckpt):
+    # rev2 (E16): True if this seed finished training before: the marker written after its evaluation, or (for a seed
+    # trained before E16 existed) an exit-0 line of exactly this command in results_rev2/run_times.csv. A checkpoint
+    # alone is not enough: train_ftt writes it at every improved epoch, also in an interrupted run.
+    if not ckpt.exists():
+        return False
+    if (ckpt.parent / f"ftt_seed{seed}.rev2_done.json").exists():
+        return True
+    rt = RESULTS / "run_times.csv"
+    if rt.exists():
+        cmd = f"src_rev2.stage2_train --set stage2.ftt.seeds=[{seed}]"
+        for line in rt.read_text(encoding="ascii").splitlines()[1:]:
+            parts = line.split(",", 3)
+            if len(parts) == 4 and parts[2] == "0" and parts[3].strip() == cmd:
+                return True
+    return False
+
+
 # ---------------------------------------------------------------- main
 
 def main():
@@ -293,6 +311,10 @@
         all_curves, ftt_infos = [], []
         for seed in s2["ftt"]["seeds"]:
             ckpt = out_dir / f"ftt_seed{seed}.pt"
+            if rev2_seed_trained(seed, ckpt):
+                # rev2 (E16): a finished seed is never retrained (its checkpoint feeds every later stage of the seed)
+                log.info(f"[ftt seed={seed}] already trained (rev2 marker or finished run), skipped")
+                continue
             model, curves, info = train_ftt(seed, Xt["train"], yt["train"], Xt["val"], yt["val"], K, class_w,
                                             sample_w, cfg, log, ckpt, meta)
             all_curves += curves
@@ -306,6 +328,8 @@
                 info[f"{split}_macro_f1"] = float(rep.loc[rep["class"] == "macro_avg", "f1"].iloc[0])
             log.info(f"[ftt seed={seed}] val macro-F1 {info['val_macro_f1']:.4f}  test macro-F1 {info['test_macro_f1']:.4f}")
             ftt_infos.append(info)
+            (out_dir / f"ftt_seed{seed}.rev2_done.json").write_text(json.dumps(info, indent=2, default=str),
+                                                                   encoding="utf-8")       # rev2 (E16) marker
             del model
             torch.cuda.empty_cache()
         pd.DataFrame(all_curves).to_csv(RESULTS / "stage2_ftt_training_curves.csv", index=False)
```

## E17 (Task 57, 2026-12-02): control b subset, cache release before and after attack chunks and around the scoring

- results_rev2\AMENDMENT_2_rev2.md (md5 776fba5027a7b79043aa6dcf3a0ed22f, read-only) was written before this change and
  before any rerun of the control b memory pilot. DECISIONS_rev2.md (9cae6f49972a81a7c9acc9bb0ca95ebb) and
  AMENDMENT_1_rev2.md (7825190685c1b896a24f33454ce57a2e) unchanged.
- Cause (handoff\54_bsubset_fix.md): the bpilot of 2 Dec failed at chunk 25 (shared 1.01 GB, reserved 8.10 GB) and at
  chunk 10 (shared 0.45 GB, reserved 7.54 GB). The peak was in the true-feature scoring (vectors, then vectors_b, all
  350 rows), not in the attack (reserved 3.54 GB at chunk 25): 3.63 GB allocated but 8.1 GB reserved, because the
  caching allocator kept the blocks of the attack and of vectors; the excess spilled into shared memory. The
  pre-registered torch.cuda.empty_cache() "between chunks and before scoring" (handoff\51_review2_plan.md 3.d item 2)
  had not been implemented in E11.
- stage9b_dplus_adaptive.py: new free_cache() (torch.cuda.empty_cache() if CUDA is initialised) and score_true(model,
  z, base, c, gs_bg, gs_seed) = free_cache, vectors, free_cache, vectors_b (same calls, same seeds). run_attack calls
  free_cache before and after every attack chunk; bpilot and attack use score_true instead of the two direct calls.
  Limits (shared < 0.5 GB, reserved < 6.5 GB, watchdog > 1.0 GB for 3 polls), chunk sizes and fallback order unchanged.
- md5 stage9b_dplus_adaptive.py: 043ae6a2ce1f7d8d9ad728ecb61d375c (E14) -> b28bbcc167acee28053776e8fdb33d70 (E17).
- GPU check (Task 57, read-only, no file written; results_rev2 and results file lists identical before and after):
  the edited bpilot() in memory at chunk 25, 350 rows, 5 steps: 2017 reserved 5.018 GB, allocated 3.633 GB, shared
  0.076 GB, scoring 2.67 s; 2018 reserved 5.010 GB, shared 0.076 GB, scoring 2.66 s; both pass. md5 of the attacked
  inputs X and of the occlusion and GradientSHAP vectors identical with and without the cache release (2017
  6405d0ef4d48585c8e85e3af8a674969 / 26fb9cab7a9d6fe6f436439f7a62fd45; 2018 4162cac822b9984adfe0bc11e69ab020 /
  942c2545fe2a7c92def5b6e7d73a2fc3). Without E17 the same in-memory run reproduced the failure (2017 reserved 8.098 GB,
  shared 0.951 GB, scoring 6.1 s; 2018 reserved 8.090 GB, shared 0.912 GB, scoring 5.7 s).
- No other module uses run_attack, bpilot or attack of stage9b (stage9c and stage9d import only constants, cfg,
  load_G, boot_diff and union_ind; cpu_analyses_rev2 imports draw2_positions).

### src_rev2/stage9b_dplus_adaptive.py (E17)

```diff
--- src_rev2/stage9b_dplus_adaptive.py (before E17)
+++ src_rev2/stage9b_dplus_adaptive.py
@@ -301,11 +301,32 @@
         idx = rows[i:i + chunk]
         gen = torch.Generator(device=dev).manual_seed(seed + 7919 + i)
         fn = terms_control(kind, model, G.tp, G.base, det, c, k_torch(K, idx, dev), gs_bg, gen)
+        free_cache()      # rev2 (E17): before every attack chunk (blocks cached by the previous chunk or scoring)
         x, z = attack_chunk(model, sub_rows(S, idx), G.tp, EPS, c, lam, nw, fn, det.thr, dev, seed + i)
         xs.append(x), zs.append(z)
+        free_cache()      # rev2 (E17): after every attack chunk
     return np.concatenate(xs), torch.cat(zs)
 
 
+def free_cache():
+    # rev2 (E17, results_rev2/AMENDMENT_2_rev2.md): the pre-registered memory step of handoff/51_review2_plan.md
+    # section 3.d item 2 (torch.cuda.empty_cache() between chunks and before scoring). Without it the caching allocator
+    # keeps the attack's and vectors' blocks while vectors_b adds new ones: 8.1 GB reserved for 3.6 GB allocated, a
+    # spill into shared memory on the 8 GB card. It releases unused cached blocks only; no computed value changes.
+    if torch.cuda.is_available() and torch.cuda.is_initialized():
+        torch.cuda.empty_cache()
+
+
+def score_true(model, z, base, c, gs_bg, gs_seed):
+    # rev2 (E17): the true-feature scoring of bpilot and attack (vectors, then vectors_b, unchanged calls and seeds),
+    # with the cache released before it and between the two calls.
+    free_cache()
+    V = vectors(model, z, base, c)
+    free_cache()
+    V.update(vectors_b(model, z, V["pred"], c, gs_bg, gs_seed))
+    return V
+
+
 def attack_seed(kind, s, name):
     return 4026 + 9500 + 17 * s + sum(map(ord, f"{kind}|{name}"))
 
@@ -521,9 +542,8 @@
                                   attack_seed(kind, s, tag), ch, dev)
                 check_valid(X, S.R, G, EPS, S, f"{year} seed {s} {name}")
                 ta = time.time() - t0
-                V = vectors(model, z, G.base, c)
+                V = score_true(model, z, G.base, c, gs_bg, c["rng_seed"] + 9900 + 100 * s)   # rev2 (E17)
                 V["ytrue"] = G.yte[G.common][rows]
-                V.update(vectors_b(model, z, V["pred"], c, gs_bg, c["rng_seed"] + 9900 + 100 * s))
                 FT = all_features(V, name, year, s, banks, Kr, c["score_batch"])
                 df = score_frame(FT, dets, {"seed": s, "eps": EPS, "attack": name, "control": kind, "pos": pos,
                                             "class": cls_names, "flipped": V["pred"] == BENIGN, "valid": True})
@@ -664,8 +684,7 @@
                                                      G.floors, G.tp, dev), f"bpilot {year}")
     wd.phase = f"bpilot {year} scoring"
     t1 = time.time()
-    V = vectors(model, z, G.base, c)
-    V.update(vectors_b(model, z, V["pred"], c, gs_bg, c["rng_seed"] + 9900))
+    V = score_true(model, z, G.base, c, gs_bg, c["rng_seed"] + 9900)       # rev2 (E17)
     torch.cuda.synchronize()
     ts = time.time() - t1
     sh_s = shared_usage_gb()
```

## E18 (Task 58, 2026-12-03): final CPU analysis script (new file, no change to existing files)

- src_rev2\cpu_final_rev2.py (new, md5 4a0037685fcf696d35b6e065ef066664): the unblinded 10-seed analysis of
  DECISIONS_rev2 items 3 to 7, CPU only (refuses to run unless CUDA_VISIBLE_DEVICES is empty). It imports the tested
  helpers of cpu_analyses_rev2.py (md5 c994bd02dd4b4cde986443f5248a481e, unchanged) and rows_rev2.py (md5
  c1f7f5a6d1695dfda2531426fba0ed8a, unchanged), and stage9b_dplus_adaptive.boot_diff for the regression check.
- Choices fixed before any result: results_rev2\cpu\final\00_ANALYSIS_CHOICES_before_results.md (read-only, md5
  8a17348a526663526d395f1fe311ae67), written before the script.
- Order: E quality checks (stop on failure), A0 regression check on seeds 0 to 2 against
  results\stage9\a8x\summary_union.csv (stop on mismatch), then A (headline, 10 seeds), B (second draw), C (control b
  subset), D (FPR at 1%, 5%, 10%). Writes only new files into results_rev2\cpu\final (refuses to overwrite) and records
  the md5 of every input file it read (E_input_md5.csv).
- One check was redefined during the smoke test (output to the scratchpad, 100 bootstrap replicates; no result
  table of parts A to D was read), before the real run: "b-subset rows_base equals the published rows_base" now
  compares flips, thresholds and every detector's below-threshold indicator exactly and reports the score differences.
  The scores agree to 1e-14 except one row (2018 seed 0, A6_lam1, pos 2564, not flipped, score_b 24.98 against
  24.90, threshold -3.43); no outcome differs.
- Run: `.venv\Scripts\python.exe -B -m src_rev2.cpu_final_rev2 --boot 10000` with CUDA_VISIBLE_DEVICES empty,
  2026-12-03 02:18:34 to 02:19:05, 28 s of analysis, exit 0.

## E19 (Task 59, 2026-12-03): extension of the final CPU analysis to 10 seeds (new file, no change to existing files)

- src_rev2\cpu_final_ext_rev2.py (new, md5 429a0d051153ff686846db3bccce001c): recomputes across the 10 seeds the three
  manuscript statements that rested on seeds 0 to 2 (handoff\55_analysis.md section 10, items 8, 9 and 15): the
  per-setting unions (V1), the headline and stand-in unions on V0 / V2, the unequal-effort union (D+ facing A1 + A8 x 3
  + A8x x 3), and the paired TPR differences D+ minus D on the rows A8x and A8 flipped (V0, V1, V2). It imports
  cpu_final_rev2.py (md5 4a0037685fcf696d35b6e065ef066664, unchanged) and reuses Data, matrices, summarise and
  keep_sets unchanged; V2 rows from src_rev2\stage9_dplus_ablation.keep_pos (unchanged). CPU only (refuses to run unless
  CUDA_VISIBLE_DEVICES is empty); writes only new files with prefix F_ and refuses to overwrite.
- Decision to recompute (not relabel) taken in Task 59 before any computation (handoff\56_paper_rev2.md); choices fixed
  before the script in results_rev2\cpu\final\00b_EXTENSION_CHOICES_before_results.md (read-only, md5
  e3323a0be77b9011170ba186b3e086e4, written 03:38:34).
- Regression check first: on seeds 0 to 2 with the original rule, all 78 values equal results\stage9\a8x\summary_union.csv
  (per seed) and summary_tpr.csv (pooled tpr_diff and n_flipped) to 1e-12.
- One fix during the smoke test (output to the scratchpad, 100 replicates): a read-only numpy array was copied before
  the in-place mask (no change to any rule).
- Run: `.venv\Scripts\python.exe -B -m src_rev2.cpu_final_ext_rev2 --boot 10000` with CUDA_VISIBLE_DEVICES empty,
  2026-12-03 03:39:42 to 03:40:08, exit 0. Outputs: F_regression_check_seeds0-2.csv, F_extension_summary.csv,
  F_extension_per_seed.csv, F_input_md5.csv, F_RUN_META.json.

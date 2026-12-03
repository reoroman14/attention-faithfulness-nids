# Task 55: CPU self-test of the src_rev2 path overlay and write guard. Run from the project root with
#   set ATTN_REV2_RESULTS=C:\attn_faithfulness_nids\results_rev2\_selftest
#   .venv\Scripts\python.exe -B -m src_rev2.selftest_rev2paths
# Writes only under the self-test root; prints PASS/FAIL per check and exits 1 on any failure.
import os
import sys

import numpy as np
import pandas as pd
import torch

from src_rev2 import rev2paths as rp
from src_rev2.utils import resolve

R = rp.RESULTS
OLD = rp.OLD_RESULTS
res = []


def check(name, cond):
    res.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  {name}")


def raises(fn, exc=PermissionError):
    try:
        fn()
    except exc:
        return True
    except Exception as e:  # noqa: BLE001
        print("   unexpected", type(e).__name__, e)
        return False
    return False


assert "_selftest" in str(rp.NEW_RESULTS), "run with ATTN_REV2_RESULTS pointing to results_rev2\\_selftest"
# ---- reading
check("old seed file falls back: stage2/ftt_seed0.pt", os.fspath(R / "stage2" / "ftt_seed0.pt") == str(OLD / "stage2" / "ftt_seed0.pt"))
check("new seed file does not fall back: stage2/ftt_seed3.pt", os.fspath(R / "stage2" / "ftt_seed3.pt") == str(rp.NEW_RESULTS / "stage2" / "ftt_seed3.pt"))
check("seed-independent input falls back: stage1/features.json", (R / "stage1" / "features.json").exists())
check("resolve('results/stage3') maps to the overlay", isinstance(resolve("results/stage3"), rp.RevPath))
check("selection.parquet readable via resolve", len(pd.read_parquet(resolve("results/stage3") / "selection.parquet")) == 4766)
check("aggregate file not read from old: stage9/a8x/summary_union.csv", not (R / "stage9" / "a8x" / "summary_union.csv").exists())
check("aggregate gate file not read from old: stage9/ablation/2017/gate0.csv", not (R / "stage9" / "ablation" / "2017" / "gate0.csv").exists())
check("old run config readable", (R / "runs" / "20261005-170553_stage6d_final" / "config.json").exists())
g = sorted(p.name for p in (R / "stage9" / "a8x" / "2017").glob("seed*/rows_A8x_lam1.parquet"))
check("glob union finds the 3 old seed files", len(g) == 3)
gg = sorted(p.name for p in (R / "stage9" / "a8x" / "2017").glob("seed*"))
check("glob of seed folders: seed0-2 only", gg == ["seed0", "seed1", "seed2"])
d = torch.load(R / "stage2" / "ftt_seed0.pt", map_location="cpu", weights_only=False)
check("torch.load through the overlay (CPU)", "state_dict" in d)
x = np.load(R / "stage9" / "a8x" / "2017" / "seed0" / "X_A8x_lam1.npz")
check("np.load through the overlay", x["X"].shape == (1044, 72))
# ---- writing
t = R / "stage9" / "a8x" / "2017" / "seed0" / "guard_test.parquet"
t.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"a": [1]}).to_parquet(t, index=False)
check("write of a RevPath goes to the new root", (rp.NEW_RESULTS / "stage9/a8x/2017/seed0/guard_test.parquet").exists()
      and not (OLD / "stage9/a8x/2017/seed0/guard_test.parquet").exists())
check("glob union then lists the new file too", len(list((R / "stage9" / "a8x" / "2017").glob("seed0/*.parquet"))) == 4)
w = R / "stage9" / "a8x" / "2017" / "seed0" / "rows_A8x_lam1.parquet"   # exists in old
pd.DataFrame({"a": [2]}).to_parquet(w, index=False)
check("write to a name that exists in old goes to new, old unchanged",
      (rp.NEW_RESULTS / "stage9/a8x/2017/seed0/rows_A8x_lam1.parquet").exists()
      and len(pd.read_parquet(OLD / "stage9/a8x/2017/seed0/rows_A8x_lam1.parquet")) == 1044)
check("after that write, reads prefer the new file", len(pd.read_parquet(w)) == 1)
with open(R / "log_test.txt", "a", encoding="utf-8") as f:
    f.write("x\n")
check("append via builtins.open goes to the new root", (rp.NEW_RESULTS / "log_test.txt").exists())
(R / "sub" / "t.txt").parent.mkdir(parents=True, exist_ok=True)
(R / "sub" / "t.txt").write_text("y", encoding="utf-8")
check("Path.write_text goes to the new root", (rp.NEW_RESULTS / "sub" / "t.txt").read_text(encoding="utf-8") == "y")
torch.save({"a": 1}, R / "sub" / "m.pt")
check("torch.save goes to the new root", (rp.NEW_RESULTS / "sub" / "m.pt").exists())
np.savez_compressed(R / "sub" / "z.npz", a=np.arange(3))
check("np.savez_compressed goes to the new root", (rp.NEW_RESULTS / "sub" / "z.npz").exists())
# ---- guard
o = OLD / "_rev2_guard_probe.txt"
check("guard: builtins.open(results\\..., 'w') refused", raises(lambda: open(o, "w")))
check("guard: open(str, 'a') refused", raises(lambda: open(str(o), "a")))
check("guard: DataFrame.to_csv(results\\...) refused", raises(lambda: pd.DataFrame({"a": [1]}).to_csv(o)))
check("guard: DataFrame.to_parquet(results\\...) refused", raises(lambda: pd.DataFrame({"a": [1]}).to_parquet(str(o))))
check("guard: np.save(results\\...) refused", raises(lambda: np.save(str(OLD / "_probe.npy"), np.arange(2))))
check("guard: np.savez(results\\...) refused", raises(lambda: np.savez(str(OLD / "_probe.npz"), a=np.arange(2))))
check("guard: torch.save(results\\...) refused", raises(lambda: torch.save({}, str(OLD / "_probe.pt"))))
check("guard: os.makedirs(results\\new) refused", raises(lambda: os.makedirs(OLD / "_probe_dir")))
check("guard: os.remove(results\\file) refused", raises(lambda: os.remove(OLD / "stage2" / "xgb.json")))
check("guard: Path(...).write_text in results refused", raises(lambda: (OLD / "_probe2.txt").write_text("x")))
check("guard: write to PROGRESS.md refused", raises(lambda: open(rp.ROOT / "PROGRESS.md", "a")))
check("guard: write to src refused", raises(lambda: open(rp.ROOT / "src" / "_probe.py", "w")))
check("nothing created in results by the probes", not any((OLD / n).exists() for n in
      ("_rev2_guard_probe.txt", "_probe.npy", "_probe.npz", "_probe.pt", "_probe_dir", "_probe2.txt")))
n_fail = sum(1 for _, ok in res if not ok)
print(f"{len(res) - n_fail} / {len(res)} checks passed")
sys.exit(1 if n_fail else 0)

# src_rev2 (Task 59, E19): extension of the final 10-seed CPU analysis to three statements that rested on seeds 0 to 2
# (handoff/55_analysis.md section 10, items 8, 9 and 15). No model is run, no GPU.
# Choices fixed before any result: results_rev2/cpu/final/00b_EXTENSION_CHOICES_before_results.md.
# Reuses the machinery of cpu_final_rev2.py unchanged (Data, union_pos, matrices, summarise, keep_sets).
# Outputs: NEW files only (prefix F_) in results_rev2/cpu/final/ (refuses to overwrite).
#   set CUDA_VISIBLE_DEVICES=
#   .venv\Scripts\python.exe -B -m src_rev2.cpu_final_ext_rev2 [--boot 10000] [--out <folder>]
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from src_rev2 import cpu_final_rev2 as F
from src_rev2 import cpu_analyses_rev2 as ca
from src_rev2.rev2paths import OLD_RESULTS
from src_rev2.rows_rev2 import A6N, A8N, A8XN, TAGS

YEARS, SEEDS10, OLD = F.YEARS, F.SEEDS10, F.OLD
UNIONS = [(f"per setting {t}: D A1+{A6N[i]}, D+ A1+{A8XN[i]}", "V1", ["A1", A6N[i]], ["A1", A8XN[i]],
           f"per setting {t}: D A1+A6_{t}, D+ A1+A8x_{t}") for i, t in enumerate(TAGS)]
UNIONS += [("headline: D A1+A6 x3, D+ A1+A8x x3", "V2", ["A1"] + A6N, ["A1"] + A8XN,
            "headline: D A1+A6x3, D+ A1+A8x x3"),
           ("stand-in: D A1+A6 x3, D+ A1+A8 x3", "V0", ["A1"] + A6N, ["A1"] + A8N, "Stage A: D A1+A6x3, D+ A1+A8x3"),
           ("stand-in: D A1+A6 x3, D+ A1+A8 x3", "V2", ["A1"] + A6N, ["A1"] + A8N, "Stage A: D A1+A6x3, D+ A1+A8x3"),
           ("unequal effort: D A1+A6 x3, D+ A1+A8 x3+A8x x3", "V1", ["A1"] + A6N, ["A1"] + A8N + A8XN,
            "sensitivity (unequal effort): D A1+A6x3, D+ A1+A8x3+A8x x3")]
TPR_ATTACKS = A8XN + A8N


def rowset(year, rv):
    if rv == "V2":
        from src_rev2.stage9_dplus_ablation import keep_pos
        return keep_pos(year, "V2")
    return ca.keep_pos(year, rv)


def tpr_matrix(rs, P, seeds, attack, keep):
    # M[s, row] = [D+ detects] - [D detects] on rows the attack flipped (at the saved thresholds); NaN otherwise
    M = np.full((len(seeds), len(P)), np.nan)
    for i, s in enumerate(seeds):
        r = rs[s][rs[s].attack == attack].drop_duplicates("pos").set_index("pos").reindex(P)
        if r.flipped.isna().any():
            raise SystemExit(f"STOP: seed {s} {attack}: {int(r.flipped.isna().sum())} rows missing")
        f = r.flipped.to_numpy(bool)
        d = (r.score_Dplus >= r.thr_Dplus).to_numpy(float) - (r.score_D >= r.thr_D).to_numpy(float)
        m = f.copy()
        if keep is not None and keep.get(s) is not None:
            m &= np.isin(P, list(keep[s]))
        M[i, m] = d[m]
    return M


def regression(D):
    pub = pd.read_csv(OLD_RESULTS / "stage9" / "a8x" / "summary_union.csv")
    tpub = pd.read_csv(OLD_RESULTS / "stage9" / "a8x" / "summary_tpr.csv")
    out, ok = [], True
    for year in YEARS:
        rs = {s: D.seed(year, s) for s in OLD}
        for name, rv, nD, nP, publab in UNIONS:
            P = sorted(set(rs[0].pos) & rowset(year, rv))
            UD, UP = F.matrices(rs, P, OLD, nD, nP, None)
            for i, s in enumerate(OLD):
                p = pub[(pub.year.astype(str) == year) & (pub.rowset == rv) & (pub.union == publab) &
                        (pub.seeds == f"seed {s}")]
                assert len(p) == 1, (year, rv, publab, s)
                v = float(np.mean(UP[i] - UD[i]))
                eq = abs(v - p.Dplus_minus_D.iloc[0]) < 1e-12 and len(P) == p.n_rows.iloc[0]
                ok &= eq
                out.append({"dataset": year, "rowset": rv, "quantity": name, "seeds": f"seed {s}", "n_rows": len(P),
                            "value": v, "published": float(p.Dplus_minus_D.iloc[0]), "equal_1e-12": eq})
        for rv in ("V0", "V1", "V2"):
            P = sorted(set(rs[0].pos) & rowset(year, rv))
            for a in TPR_ATTACKS:
                M = tpr_matrix(rs, P, OLD, a, None)
                v = float(np.nanmean(M))
                p = tpub[(tpub.year.astype(str) == year) & (tpub.rowset == rv) & (tpub.attack == a)]
                assert len(p) == 1, (year, rv, a)
                eq = abs(v - p.tpr_diff.iloc[0]) < 1e-12 and int(np.isfinite(M).sum()) == p.n_flipped.iloc[0]
                ok &= eq
                out.append({"dataset": year, "rowset": rv, "quantity": f"paired TPR difference D+ minus D, {a}",
                            "seeds": "pooled 0-2", "n_rows": int(np.isfinite(M).sum()), "value": v,
                            "published": float(p.tpr_diff.iloc[0]), "equal_1e-12": eq})
    return pd.DataFrame(out), ok


def extension(D, n_boot):
    summ, per = [], []
    for year in YEARS:
        rs = {s: D.seed(year, s) for s in SEEDS10}
        keep = F.keep_sets(year, "primary")
        for name, rv, nD, nP, _ in UNIONS:
            P = sorted(set(rs[0].pos) & rowset(year, rv))
            UD, UP = F.matrices(rs, P, SEEDS10, nD, nP, keep)
            M = UP - UD
            key = f"rev2ext|union|{year}|{rv}|{name}"
            rec, pv = F.summarise(M, n_boot, key, 10)
            summ.append({"dataset": year, "rowset": rv, "row_rule": "primary", "quantity": name, "kind": "union",
                         "mean_D": float(np.nanmean(UD, 1).mean()), "mean_Dplus": float(np.nanmean(UP, 1).mean()),
                         **rec})
            for i, s in enumerate(SEEDS10):
                per.append({"dataset": year, "rowset": rv, "row_rule": "primary", "quantity": name, "seed": s,
                            "n_rows": int(np.isfinite(M[i]).sum()), "D": float(np.nanmean(UD[i])),
                            "Dplus": float(np.nanmean(UP[i])), "value": float(pv[i])})
        for rv in ("V0", "V1", "V2"):
            P = sorted(set(rs[0].pos) & rowset(year, rv))
            for a in TPR_ATTACKS:
                M = tpr_matrix(rs, P, SEEDS10, a, keep)
                tD, tP = [], []
                for s in SEEDS10:
                    r = rs[s][rs[s].attack == a].drop_duplicates("pos").set_index("pos").reindex(P)
                    m = r.flipped.to_numpy(bool).copy()
                    if keep.get(s) is not None:
                        m &= np.isin(P, list(keep[s]))
                    tD.append(float((r.score_D >= r.thr_D).to_numpy()[m].mean()))
                    tP.append(float((r.score_Dplus >= r.thr_Dplus).to_numpy()[m].mean()))
                name = f"paired TPR difference D+ minus D, {a}"
                key = f"rev2ext|tpr|{year}|{rv}|{a}"
                rec, pv = F.summarise(M, n_boot, key, 10)
                summ.append({"dataset": year, "rowset": rv, "row_rule": "primary", "quantity": name, "kind": "tpr",
                             "mean_D": float(np.mean(tD)), "mean_Dplus": float(np.mean(tP)), **rec})
                for i, s in enumerate(SEEDS10):
                    per.append({"dataset": year, "rowset": rv, "row_rule": "primary", "quantity": name, "seed": s,
                                "n_rows": int(np.isfinite(M[i]).sum()), "D": tD[i], "Dplus": tP[i],
                                "value": float(pv[i])})
    return pd.DataFrame(summ), pd.DataFrame(per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out:
        from pathlib import Path
        F.OUT = Path(a.out)
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise SystemExit("STOP: run with CUDA_VISIBLE_DEVICES= (empty)")
    F.OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    D = F.Data()
    reg, ok = regression(D)
    F.save(reg, "F_regression_check_seeds0-2.csv")
    print(reg.to_string())
    if not ok:
        raise SystemExit("STOP: regression check on seeds 0 to 2 does not reproduce the published files")
    t1 = time.time()
    summ, per = extension(D, a.boot)
    F.save(summ, "F_extension_summary.csv")
    F.save(per, "F_extension_per_seed.csv")
    inp = pd.DataFrame([{"file": p, "md5": F.md5(p), "bytes": os.path.getsize(p)} for p in sorted(F.INPUTS)])
    F.save(inp, "F_input_md5.csv")
    meta = {"n_boot": a.boot, "seconds_regression": t1 - t0, "seconds_extension": time.time() - t1,
            "n_input_files": len(inp), "written": F.WRITTEN}
    p = F.OUT / "F_RUN_META.json"
    if os.path.exists(os.fspath(p)):
        raise SystemExit(f"STOP: {p} exists")
    p.write_text(json.dumps(meta, indent=2), encoding="ascii")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

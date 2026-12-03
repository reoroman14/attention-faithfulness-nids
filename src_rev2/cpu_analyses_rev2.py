# src_rev2 (Task 55): CPU-only analyses for the revision-2 plan, on the saved seeds 0 to 2 (no model is run).
# Outputs: results_rev2/cpu/. Run from the project root with the GPU hidden:
#   set CUDA_VISIBLE_DEVICES=
#   .venv\Scripts\python.exe -B -m src_rev2.cpu_analyses_rev2 [--seeds 0 1 2] [--boot 10000]
#
# (a) realised test FPR of D, D_plus and every control (scores_neg_test_eps1.parquet), all negatives and the negatives
#     without a near duplicate in the training set: Clopper-Pearson 95% per seed and pooled over seeds, and the
#     seed-level t interval (S-1 df) of the per-seed FPR.
# (b) thresholds of D and D_plus at 1%, 5%, 10% FPR from the 50,000 held-out validation negatives (saved defenders
#     applied to the saved held-out features; the 5% threshold must equal the saved one exactly); realised test FPR at
#     each threshold; equal-effort union recomputed from the saved per-row scores with D facing A1 + A6x x 3 and D_plus
#     facing A1 + A8x x 3 ("candidates optimised for the 5% threshold, evaluated at the stated threshold").
# (c) headline Delta (D_plus under A1 + A8x x 3 minus D under A1 + A6 x 3), V1 and V0, both datasets: per seed,
#     two-way crossed bootstrap (seeds and source rows, same row draw for every drawn seed), seed-level t interval,
#     counts of seeds above / below / equal to 0, conditional row-cluster bootstrap (seeds fixed), variance components.
#     With 3 seeds this is a METHOD CHECK, not the answer to Reviewer 1.
# (d) eligible-share table (rows correct under all seeds per class) and the counts of the second draw.
# (e) check: D and D_plus union indicators from rows_base equal those from the Stage 9 scores (input of new seeds).
import argparse
import io
import json
import pickle
import zlib

import numpy as np
import pandas as pd
import torch
from scipy import stats

from src_rev2.rev2paths import RESULTS, OLD_RESULTS
from src_rev2.rows_rev2 import A6N, A6XN, A8XN, COMMON, a6x_rows, a8x_rows, base_rows_any

OUT = RESULTS / "cpu"
YEARS = ["2017", "2018"]
DEF_DIR = {"2017": RESULTS / "stage6" / "final", "2018": RESULTS / "stage7" / "stage7e"}
SEL = {"2017": RESULTS / "stage3" / "selection.parquet", "2018": RESULTS / "stage7" / "stage7c" / "raw" / "selection.parquet"}
TEST = {"2017": RESULTS / "stage1" / "test.parquet", "2018": RESULTS / "stage7" / "data" / "test.parquet"}
DETS = ["D", "Dplus", "a1", "a1s", "a2", "a2s", "b", "c0", "c1", "c2"]
FPRS = [0.01, 0.05, 0.10]
LABEL_B = "candidates optimised for the 5% threshold, evaluated at the stated threshold"
ND_THR = 1e-3


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def tint(v, a=0.05):
    v = np.asarray(v, float)
    m = float(v.mean())
    if len(v) < 2:
        return m, np.nan, np.nan
    h = stats.t.ppf(1 - a / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, float(m - h), float(m + h)


def keep_pos(year, variant):
    sel = pd.read_parquet(SEL[year])
    nd = pd.read_parquet(RESULTS / "stage8" / f"neardup_rows_{year}.parquet").set_index("test_row")["nn_dist_exact"]
    dist = nd.reindex(sel["test_row"].to_numpy()).to_numpy()
    k = sel["class"].isin(COMMON).to_numpy().copy()
    if variant == "V1":
        k &= ~(dist < ND_THR)
    return set(np.flatnonzero(k))


class CPUUnpickler(pickle.Unpickler):
    def find_class(self, m, n):
        if m == "torch.storage" and n == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        if n == "LinearDefender" and m in ("__main__", "src.stage6d_final"):
            # the 2017 defenders were pickled by stage6d_final run as __main__; same class code in the src_rev2 copy
            from src_rev2.stage6d_final import LinearDefender
            return LinearDefender
        return super().find_class(m, n)


def load_defs(year, s):
    with open(DEF_DIR[year] / f"seed{s}" / "defenders_eps1.pkl", "rb") as f:
        return CPUUnpickler(f).load()


def union(R, det, names, thr=None):
    sub = R[R.attack.isin(names)]
    t = sub[f"thr_{det}"] if thr is None else thr
    return (sub.flipped & (sub[f"score_{det}"] < t)).groupby([sub.seed, sub.pos]).any()


# ---------------------------------------------------------------- (a) realised FPR

def neg_flags(year, s):
    te = np.load(RESULTS / "stage9" / "ablation" / year / f"seed{s}" / "indices.npz")["te"]
    lab = pd.read_parquet(TEST[year], columns=["label_id"])["label_id"].to_numpy()
    tr = np.flatnonzero(lab == 0)[te]
    nd = pd.read_parquet(RESULTS / "stage8" / f"neardup_rows_{year}.parquet").set_index("test_row")["nn_dist_exact"]
    return nd.reindex(tr).to_numpy() < ND_THR


def part_a(seeds):
    rows, summ = [], []
    for year in YEARS:
        per = {}
        for s in seeds:
            N = pd.read_parquet(RESULTS / "stage9" / "ablation" / year / f"seed{s}" / "scores_neg_test_eps1.parquet")
            flag = neg_flags(year, s)
            assert len(flag) == len(N)
            for det in DETS:
                fp = (N[f"score_{det}"] >= N[f"thr_{det}"]).to_numpy()
                for sub, m in (("all", np.ones(len(N), bool)), ("non_flagged", ~flag)):
                    k, n = int(fp[m].sum()), int(m.sum())
                    lo, hi = cp(k, n)
                    rows.append({"dataset": year, "seed": s, "detector": det, "negatives": sub, "n": n, "n_fp": k,
                                 "fpr": k / n, "cp_lo": lo, "cp_hi": hi, "n_flagged": int(flag.sum())})
                    per.setdefault((det, sub), []).append((k, n))
        for (det, sub), kn in per.items():
            K, N_ = sum(k for k, _ in kn), sum(n for _, n in kn)
            m, lo, hi = tint([k / n for k, n in kn])
            plo, phi = cp(K, N_)
            summ.append({"dataset": year, "detector": det, "negatives": sub, "seeds": " ".join(map(str, seeds)),
                         "fpr_seed_mean": m, "seed_t_lo": lo, "seed_t_hi": hi,
                         "fpr_seed_min": min(k / n for k, n in kn), "fpr_seed_max": max(k / n for k, n in kn),
                         "pooled_n": N_, "pooled_fp": K, "pooled_fpr": K / N_, "pooled_cp_lo": plo, "pooled_cp_hi": phi})
    return pd.DataFrame(rows), pd.DataFrame(summ)


# ---------------------------------------------------------------- (b) other FPR targets

def part_b(seeds):
    thr_rows, fpr_rows, uni_rows = [], [], []
    for year in YEARS:
        R_all = []
        for s in seeds:
            DEF = load_defs(year, s)
            held = pd.read_parquet(RESULTS / "stage9" / "ablation" / year / f"seed{s}" / "neg_val_held.scores.parquet")
            feats = pd.concat([held[["msp", "margin", "mahalanobis_benign", "knn5_benign"]],
                               -held[[c for c in held.columns if c.startswith("cons_")]]], axis=1)
            N = pd.read_parquet(RESULTS / "stage9" / "ablation" / year / f"seed{s}" / "scores_neg_test_eps1.parquet")
            thr = {}
            for det, key in (("D", "D"), ("Dplus", "Dp")):
                o = DEF[key]
                dec = o.decision(feats[o.cols].to_numpy())
                for f in FPRS:
                    t = float(np.quantile(dec, 1 - f))
                    thr[(det, f)] = t
                    rec = {"dataset": year, "seed": s, "detector": det, "fpr_target": f, "threshold": t,
                           "n_held": len(dec)}
                    if f == 0.05:
                        rec["saved_threshold"] = o.thr
                        rec["abs_diff_vs_saved"] = abs(t - o.thr)
                        rec["equal_to_saved"] = t == o.thr
                    thr_rows.append(rec)
                    k, n = int((N[f"score_{det}"] >= t).sum()), len(N)
                    lo, hi = cp(k, n)
                    fpr_rows.append({"dataset": year, "seed": s, "detector": det, "fpr_target": f, "n": n, "n_fp": k,
                                     "fpr": k / n, "cp_lo": lo, "cp_hi": hi})
            base = base_rows_any(year, s)
            R = pd.concat([base] + a6x_rows(year, s) + a8x_rows(year, s), ignore_index=True)
            for f in FPRS:
                R[f"thrnew_D_{f}"] = thr[("D", f)]
                R[f"thrnew_Dplus_{f}"] = thr[("Dplus", f)]
            R_all.append(R)
        R = pd.concat(R_all, ignore_index=True)
        for rv in ("V0", "V1"):
            Rv = R[R.pos.isin(keep_pos(year, rv))]
            for f in FPRS:
                uD = union(Rv, "D", ["A1"] + A6XN, Rv[Rv.attack.isin(["A1"] + A6XN)][f"thrnew_D_{f}"])
                uP = union(Rv, "Dplus", ["A1"] + A8XN, Rv[Rv.attack.isin(["A1"] + A8XN)][f"thrnew_Dplus_{f}"])
                U = pd.concat([uD.rename("D"), uP.rename("Dplus")], axis=1).reset_index()
                for lab, sd in [(f"seed {q}", [q]) for q in seeds] + [("pooled", seeds)]:
                    u = U[U.seed.isin(sd)]
                    uni_rows.append({"dataset": year, "rowset": rv, "fpr_target": f, "seeds": lab, "n_rows": len(u),
                                     "undet_D": u.D.mean(), "undet_Dplus": u.Dplus.mean(),
                                     "Dplus_minus_D": u.Dplus.mean() - u.D.mean(),
                                     "candidates": "D: A1 + A6x x 3; D+: A1 + A8x x 3", "label": LABEL_B})
    return pd.DataFrame(thr_rows), pd.DataFrame(fpr_rows), pd.DataFrame(uni_rows)


# ---------------------------------------------------------------- (c) uncertainty across seeds and source rows

def delta_matrix(year, seeds, rv):
    R = pd.concat([pd.concat([base_rows_any(year, s)] + a8x_rows(year, s), ignore_index=True) for s in seeds],
                  ignore_index=True)
    R = R[R.pos.isin(keep_pos(year, rv))]
    U = pd.concat([union(R, "D", ["A1"] + A6N).rename("D"), union(R, "Dplus", ["A1"] + A8XN).rename("Dplus")],
                  axis=1).reset_index()
    U["d"] = U.Dplus.astype(float) - U.D.astype(float)
    M = U.pivot(index="seed", columns="pos", values="d").reindex(seeds)
    return M                                             # seeds x source rows; NaN = row not available for that seed


def boot_est(M, cs, cr):
    # weighted mean over the (seed, row) cells of M with seed counts cs and row counts cr; NaN cells are skipped
    W = np.isfinite(M).astype(float)
    Z = np.nan_to_num(M)
    num = np.einsum("bs,sr,br->b", cs, Z, cr)
    den = np.einsum("bs,sr,br->b", cs, W, cr)
    return num / den


def part_c(seeds, n_boot):
    out, comp = [], []
    for year in YEARS:
        for rv in ("V1", "V0"):
            M = delta_matrix(year, seeds, rv).to_numpy(float)
            S, Rn = M.shape
            per_seed = np.nanmean(M, 1)
            est = float(np.nanmean(M))
            rng = np.random.default_rng(zlib.crc32(f"rev2|{year}|{rv}|crossed".encode()))
            res = []
            for b0 in range(0, n_boot, 500):
                b = min(500, n_boot - b0)
                cs = np.stack([np.bincount(rng.integers(0, S, S), minlength=S) for _ in range(b)]).astype(float)
                cr = np.stack([np.bincount(rng.integers(0, Rn, Rn), minlength=Rn) for _ in range(b)]).astype(float)
                res.append(boot_est(M, cs, cr))
            crossed = np.concatenate(res)
            rng2 = np.random.default_rng(zlib.crc32(f"rev2|{year}|{rv}|cluster".encode()))
            res = []
            for b0 in range(0, n_boot, 500):
                b = min(500, n_boot - b0)
                cs = np.ones((b, S))
                cr = np.stack([np.bincount(rng2.integers(0, Rn, Rn), minlength=Rn) for _ in range(b)]).astype(float)
                res.append(boot_est(M, cs, cr))
            cluster = np.concatenate(res)
            m, tlo, thi = tint(per_seed)
            out.append({"dataset": year, "rowset": rv, "seeds": " ".join(map(str, seeds)), "n_seeds": S,
                        "n_rows_per_seed": Rn, "delta_pooled": est, "delta_seed_mean": m,
                        "per_seed": " / ".join(f"{x:+.3f}" for x in per_seed),
                        "n_seeds_above_0": int((per_seed > 0).sum()), "n_seeds_below_0": int((per_seed < 0).sum()),
                        "n_seeds_equal_0": int((per_seed == 0).sum()),
                        "seed_t_lo": tlo, "seed_t_hi": thi, "t_df": S - 1,
                        "crossed_boot_lo": float(np.percentile(crossed, 2.5)),
                        "crossed_boot_hi": float(np.percentile(crossed, 97.5)),
                        "cluster_rows_cond_lo": float(np.percentile(cluster, 2.5)),
                        "cluster_rows_cond_hi": float(np.percentile(cluster, 97.5)), "n_boot": n_boot,
                        "label": "METHOD CHECK on seeds 0-2 only; not the answer (3 seeds)"})
            # two-way random-effects ANOVA without replication (method of moments), complete rows only
            C = M[:, np.isfinite(M).all(0)]
            S2, R2 = C.shape
            g = C.mean()
            ms_seed = R2 * ((C.mean(1) - g) ** 2).sum() / (S2 - 1)
            ms_row = S2 * ((C.mean(0) - g) ** 2).sum() / (R2 - 1)
            res_ = C - C.mean(1, keepdims=True) - C.mean(0, keepdims=True) + g
            ms_res = (res_ ** 2).sum() / ((S2 - 1) * (R2 - 1))
            v_seed, v_row = max((ms_seed - ms_res) / R2, 0.0), max((ms_row - ms_res) / S2, 0.0)
            comp.append({"dataset": year, "rowset": rv, "n_seeds": S2, "n_rows": R2, "ms_seed": ms_seed,
                         "ms_row": ms_row, "ms_residual": ms_res, "var_seed": v_seed, "var_row": v_row,
                         "var_residual": ms_res,
                         "var_of_mean_seed_part": v_seed / S2, "var_of_mean_row_part": v_row / R2,
                         "var_of_mean_residual_part": ms_res / (S2 * R2),
                         "se_of_mean_total": float(np.sqrt(v_seed / S2 + v_row / R2 + ms_res / (S2 * R2))),
                         "label": "METHOD CHECK on seeds 0-2 only"})
    return pd.DataFrame(out), pd.DataFrame(comp)


# ---------------------------------------------------------------- (d) eligibility and second draw

def part_d():
    rows = []
    files = {"2017": OLD_RESULTS / "stage3_selection_counts.csv",
             "2018": OLD_RESULTS / "stage7" / "stage7c" / "stage7c_selection_counts.csv"}
    for year, f in files.items():
        t = pd.read_csv(f)
        for _, r in t.iterrows():
            rows.append({"dataset": year, "class": r["class"], "common_class": r["class"] in COMMON,
                         "test_rows": int(r["test_support"]),
                         **{f"correct_seed{s}": int(r[f"correct_seed{s}"]) for s in (0, 1, 2)},
                         "correct_all_3_seeds": int(r["correct_all_seeds"]),
                         "eligible_share": r["correct_all_seeds"] / r["test_support"],
                         "random_order_rows": int(r["selected"])})
    elig = pd.DataFrame(rows)
    from src_rev2.stage9b_dplus_adaptive import draw2_positions
    d2 = []
    for year in YEARS:
        sel = pd.read_parquet(SEL[year])
        v1 = keep_pos(year, "V1")
        p1 = np.flatnonzero((sel["class"] != "benign").to_numpy() & (sel["rank_in_class"] < 150).to_numpy()) \
            if year == "2017" else np.load(RESULTS / "stage7" / "stage7d" / "stage7d_source_positions.npy")
        p2 = draw2_positions(year, 150, 300)
        assert not set(p1) & set(p2)
        for cn in COMMON:
            a = [p for p in p1 if sel["class"].iat[p] == cn]
            b = [p for p in p2 if sel["class"].iat[p] == cn]
            d2.append({"dataset": year, "class": cn, "draw1_rows": len(a), "draw1_V1": sum(p in v1 for p in a),
                       "draw2_rows": len(b), "draw2_V1": sum(p in v1 for p in b),
                       "draw2_rank_min": int(sel["rank_in_class"].to_numpy()[b].min()) if b else None,
                       "draw2_rank_max": int(sel["rank_in_class"].to_numpy()[b].max()) if b else None})
    return elig, pd.DataFrame(d2)


# ---------------------------------------------------------------- (e) base rows check

def part_e(seeds):
    out = []
    for year in YEARS:
        for s in seeds:
            a = base_rows_any(year, s, prefer="rows_base")
            b = base_rows_any(year, s, prefer="scores")
            for det in ("D", "Dplus"):
                ua, ub = union(a, det, ["A1"] + A6N), union(b, det, ["A1"] + A6N)
                j = pd.concat([ua.rename("a"), ub.rename("b")], axis=1)
                m = a.merge(b, on=["attack", "pos"], suffixes=("_a", "_b"))
                out.append({"dataset": year, "seed": s, "detector": det, "rows_a": len(a), "rows_b": len(b),
                            "union_rows": len(j), "union_equal": bool((j.a == j.b).all()),
                            "max_abs_score_diff": float(np.abs(m[f"score_{det}_a"] - m[f"score_{det}_b"]).max()),
                            "flipped_equal": bool((m.flipped_a == m.flipped_b).all())})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    assert torch.cuda.device_count() == 0 or not torch.cuda.is_initialized()
    OUT.mkdir(parents=True, exist_ok=True)
    fa, fa_s = part_a(a.seeds)
    fa.to_csv(OUT / "a_fpr_realised_per_seed.csv", index=False)
    fa_s.to_csv(OUT / "a_fpr_realised_summary.csv", index=False)
    tb, fb, ub = part_b(a.seeds)
    tb.to_csv(OUT / "b_thresholds.csv", index=False)
    fb.to_csv(OUT / "b_fpr_at_targets.csv", index=False)
    ub.to_csv(OUT / "b_union_at_targets.csv", index=False)
    c, comp = part_c(a.seeds, a.boot)
    c.to_csv(OUT / "c_headline_uncertainty_method_check.csv", index=False)
    comp.to_csv(OUT / "c_variance_components_method_check.csv", index=False)
    elig, d2 = part_d()
    elig.to_csv(OUT / "d_eligible_share.csv", index=False)
    d2.to_csv(OUT / "d_second_draw_counts.csv", index=False)
    part_e(a.seeds).to_csv(OUT / "check_base_rows.csv", index=False)
    print("written:", sorted(p.name for p in OUT.new.iterdir()))


if __name__ == "__main__":
    main()

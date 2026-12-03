# src_rev2 (Task 58, E18): final unblinded CPU analysis of the revision-2 runs (no model is run, no GPU).
# Choices fixed before any result: results_rev2/cpu/final/00_ANALYSIS_CHOICES_before_results.md.
# Outputs: NEW files only, in results_rev2/cpu/final/ (the script refuses to overwrite any file).
# Run from the project root with the GPU hidden:
#   set CUDA_VISIBLE_DEVICES=
#   .venv\Scripts\python.exe -B -m src_rev2.cpu_final_rev2 [--boot 10000]
# Order: E (quality checks; stop on failure) -> A0 (regression check on seeds 0-2; stop on mismatch) -> A, B, C, D.
import argparse
import hashlib
import json
import os
import time
import zlib

import numpy as np
import pandas as pd

from src_rev2.rev2paths import RESULTS, OLD_RESULTS
from src_rev2.rows_rev2 import A6N, A6XN, A8N, A8XN, COMMON, TAGS, a6x_rows, a8_rows, a8x_rows, base_rows_any, \
    draw2_rows
from src_rev2 import cpu_analyses_rev2 as ca

OUT = RESULTS / "cpu" / "final"
YEARS = ["2017", "2018"]
SEEDS10 = list(range(10))
OLD = [0, 1, 2]
CONTROLS = ["c0", "c1", "c2", "a1", "a2"]
PUBLISHED = {"2017": ([+0.114, -0.037, +0.149], +0.075, (+0.061, +0.090)),
             "2018": ([-0.050, +0.040, +0.039], +0.009, (+0.001, +0.018))}
HEAD = ("headline", ["A1"] + A6N, ["A1"] + A8XN)
LAB_SEEDS = "across training seeds (model initialisation, data order, negative draws and attack noise vary with the seed)"
LAB_COND = "conditional on the {S} trained seeds; does not show that the effect holds across initialisations"
LAB_B = ca.LABEL_B

# ---------------------------------------------------------------- input bookkeeping (md5 of every file read)

INPUTS = set()
_rp, _rc, _nl = pd.read_parquet, pd.read_csv, np.load


def _note(p):
    INPUTS.add(os.path.abspath(os.fspath(p)))


def _read_parquet(p, *a, **k):
    _note(p)
    return _rp(p, *a, **k)


def _read_csv(p, *a, **k):
    if isinstance(p, (str, os.PathLike)):
        _note(p)
    return _rc(p, *a, **k)


def _np_load(p, *a, **k):
    _note(p)
    return _nl(p, *a, **k)


pd.read_parquet, pd.read_csv, np.load = _read_parquet, _read_csv, _np_load
_load_defs0 = ca.load_defs


def load_defs(year, s):
    _note(ca.DEF_DIR[year] / f"seed{s}" / "defenders_eps1.pkl")
    return _load_defs0(year, s)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


WRITTEN = []


def save(df, name):
    p = OUT / name
    if os.path.exists(os.fspath(p)):
        raise SystemExit(f"STOP: {p} exists; this script never overwrites a file")
    df.to_csv(p, index=False)
    WRITTEN.append(name)


# ---------------------------------------------------------------- loading

def a1only_correct(year, s):
    # Decision 3: pos -> clean_correct of seed s (seeds 3 to 9). Seeds 0 to 2: None (all source rows correct by selection).
    if s in OLD:
        return None
    d = RESULTS / ("stage5" if year == "2017" else "stage7/stage7d") / f"seed{s}" / "a1only_constrained_A1_eps1.parquet"
    a = pd.read_parquet(d)
    return a.set_index("pos")[["class", "clean_correct"]]


class Data:
    # every row of seed s of the first draw: A1, A6 x 3, A6x x 3, A8x x 3, A8 x 3 (attack name in column attack)
    def __init__(self):
        self.rows, self.files = {}, {}

    def seed(self, year, s):
        if (year, s) not in self.rows:
            base = base_rows_any(year, s)
            parts = [base] + a8x_rows(year, s) + a6x_rows(year, s) + a8_rows(year, s, base.pos)
            cols = ["seed", "attack", "pos", "class", "flipped", "score_D", "score_Dplus", "thr_D", "thr_Dplus"]
            self.rows[(year, s)] = pd.concat([p[cols] for p in parts], ignore_index=True)
        return self.rows[(year, s)]


def union_pos(R, det, names, thr=None):
    sub = R[R.attack.isin(names)]
    t = sub[f"thr_{det}"].to_numpy() if thr is None else thr
    return pd.Series(sub.flipped.to_numpy() & (sub[f"score_{det}"].to_numpy() < t), index=sub.pos.to_numpy()) \
        .groupby(level=0).any()


def matrices(rowsets, P, seeds, nD, nP, keep=None, thr=None):
    # rowsets: {seed: DataFrame}; P: fixed list of positions; keep: {seed: set of retained pos} or None
    # thr: {seed: (thrD, thrP)} to override the saved thresholds. Returns UD, UP (S x R float, NaN = dropped).
    S, R = len(seeds), len(P)
    UD, UP = np.full((S, R), np.nan), np.full((S, R), np.nan)
    for i, s in enumerate(seeds):
        Rs = rowsets[s]
        tD, tP = (None, None) if thr is None else thr[s]
        uD = union_pos(Rs, "D", nD, tD).reindex(P)
        uP = union_pos(Rs, "Dplus", nP, tP).reindex(P)
        if uD.isna().any() or uP.isna().any():
            raise SystemExit(f"STOP: seed {s}: union missing for {int(uD.isna().sum())} / {int(uP.isna().sum())} rows")
        m = np.ones(R, bool) if keep is None or keep.get(s) is None else np.isin(P, list(keep[s]))
        UD[i, m], UP[i, m] = uD.to_numpy(float)[m], uP.to_numpy(float)[m]
    return UD, UP


# ---------------------------------------------------------------- statistics

def boot_seedmean(M, n_boot, key, seeds_fixed=False):
    # replicate = mean over drawn seeds of (mean over drawn rows retained by that seed); rows drawn once per replicate
    S, R = M.shape
    W, Z = np.isfinite(M).astype(float), np.nan_to_num(M)
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    out = []
    for b0 in range(0, n_boot, 500):
        b = min(500, n_boot - b0)
        cs = np.ones((b, S)) if seeds_fixed else \
            np.stack([np.bincount(rng.integers(0, S, S), minlength=S) for _ in range(b)]).astype(float)
        cr = np.stack([np.bincount(rng.integers(0, R, R), minlength=R) for _ in range(b)]).astype(float)
        num, den = cr @ Z.T, cr @ W.T                       # b x S
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = num / den
        if np.isnan(ratio[cs > 0]).any():
            raise SystemExit(f"STOP: bootstrap {key}: a drawn seed has no retained drawn row")
        out.append(np.nansum(cs * np.nan_to_num(ratio), 1) / S)
    return np.concatenate(out)


def summarise(M, n_boot, key, S_label, crossed=True):
    per = np.nanmean(M, 1)
    m, tlo, thi = ca.tint(per)
    rec = {"n_seeds": M.shape[0], "n_rows_fixed_set": M.shape[1],
           "rows_per_seed": " ".join(str(int(np.isfinite(r).sum())) for r in M),
           "seed_mean": float(per.mean()), "cell_pooled": float(np.nanmean(M)),
           "per_seed": " / ".join(f"{x:+.3f}" for x in per),
           "n_seeds_above_0": int((per > 0).sum()), "n_seeds_below_0": int((per < 0).sum()),
           "n_seeds_equal_0": int((per == 0).sum()), "seed_sd": float(per.std(ddof=1)) if len(per) > 1 else np.nan,
           "seed_t_lo": tlo, "seed_t_hi": thi, "t_df": M.shape[0] - 1}
    if crossed:
        c = boot_seedmean(M, n_boot, key + "|crossed")
        rec.update({"crossed_boot_lo": float(np.percentile(c, 2.5)), "crossed_boot_hi": float(np.percentile(c, 97.5)),
                    "crossed_rng_key": key + "|crossed"})
    c = boot_seedmean(M, n_boot, key + "|cluster", seeds_fixed=True)
    rec.update({"cond_rows_lo": float(np.percentile(c, 2.5)), "cond_rows_hi": float(np.percentile(c, 97.5)),
                "cond_rng_key": key + "|cluster", "n_boot": n_boot,
                "label_crossed": LAB_SEEDS, "label_cond": LAB_COND.format(S=M.shape[0])})
    return rec, per


def var_components(M):
    C = M[:, np.isfinite(M).all(0)]
    S2, R2 = C.shape
    g = C.mean()
    ms_seed = R2 * ((C.mean(1) - g) ** 2).sum() / (S2 - 1)
    ms_row = S2 * ((C.mean(0) - g) ** 2).sum() / (R2 - 1)
    res = C - C.mean(1, keepdims=True) - C.mean(0, keepdims=True) + g
    ms_res = (res ** 2).sum() / ((S2 - 1) * (R2 - 1))
    v_seed, v_row = max((ms_seed - ms_res) / R2, 0.0), max((ms_row - ms_res) / S2, 0.0)
    tot = v_seed / S2 + v_row / R2 + ms_res / (S2 * R2)
    return {"n_seeds": S2, "n_rows_complete": R2, "ms_seed": ms_seed, "ms_row": ms_row, "ms_residual": ms_res,
            "var_seed": v_seed, "var_row": v_row, "var_residual_interaction": ms_res,
            "var_of_mean_seed_part": v_seed / S2, "var_of_mean_row_part": v_row / R2,
            "var_of_mean_residual_part": ms_res / (S2 * R2), "se_of_mean_total": float(np.sqrt(tot)),
            "share_seed": (v_seed / S2) / tot if tot > 0 else np.nan}


# ---------------------------------------------------------------- E: quality checks

def part_e(D):
    cnt, nan_rows, thr_rows, set_rows, fail = [], [], [], [], []
    src = {}
    for year in YEARS:
        for s in SEEDS10:
            R = D.seed(year, s)
            used = ["flipped", "score_D", "score_Dplus", "thr_D", "thr_Dplus", "pos"]
            DEF = load_defs(year, s)
            neg = pd.read_parquet(RESULTS / "stage9" / "ablation" / year / f"seed{s}" / "scores_neg_test_eps1.parquet")
            possets = {}
            for att in ["A1"] + A6N + A6XN + A8XN + A8N:
                r = R[R.attack == att]
                cnt.append({"dataset": year, "seed": s, "attack": att, "rows": len(r)})
                n_nan = int(r[used].isna().sum().sum())
                nan_rows.append({"dataset": year, "seed": s, "attack": att, "n_missing_in_used_columns": n_nan})
                if len(r) == 0 or n_nan:
                    fail.append(f"{year} seed {s} {att}: rows {len(r)}, missing {n_nan}")
                possets[att] = frozenset(r.pos)
                if r.pos.duplicated().any():
                    fail.append(f"{year} seed {s} {att}: duplicated pos")
                for det, key in (("D", "D"), ("Dplus", "Dp")):
                    u = np.unique(r[f"thr_{det}"].to_numpy())
                    ok = len(u) == 1 and u[0] == DEF[key].thr and u[0] == neg[f"thr_{det}"].iat[0]
                    thr_rows.append({"dataset": year, "seed": s, "attack": att, "detector": det,
                                     "n_distinct_thr_in_rows": len(u), "thr_rows": u[0] if len(u) else np.nan,
                                     "thr_saved_defender": DEF[key].thr, "thr_neg_file": neg[f"thr_{det}"].iat[0],
                                     "equal": bool(ok)})
                    if not ok:
                        fail.append(f"{year} seed {s} {att} {det}: threshold differs")
            ref = possets["A1"]
            same = all(v == ref for v in possets.values())
            src.setdefault(year, ref)
            same_fixed = ref == src[year]
            cls = R.drop_duplicates("pos").set_index("pos")["class"]
            a1o = a1only_correct(year, s)
            a1_ok = True if a1o is None else (set(a1o.index) >= set(ref) and
                                             (a1o.loc[list(ref), "class"].to_numpy() == cls.loc[list(ref)].to_numpy()).all())
            set_rows.append({"dataset": year, "seed": s, "n_source_rows": len(ref),
                             "same_pos_set_all_attack_files": same, "same_as_seed0_fixed_set": same_fixed,
                             "a1only_covers_rows_and_classes_agree": bool(a1_ok),
                             "n_misclassified_dropped": 0 if a1o is None else int((~a1o.loc[list(ref), "clean_correct"]).sum())})
            if not (same and same_fixed and a1_ok):
                fail.append(f"{year} seed {s}: source-row sets inconsistent")
    # second draw
    d2 = []
    for year in YEARS:
        p_ref = None
        for s in OLD:
            R = draw2_rows(year, s)
            sets = {a: frozenset(R[R.attack == a].pos) for a in R.attack.unique()}
            ref = sets["A1"]
            p_ref = p_ref or ref
            n_nan = int(R[["flipped", "score_D", "score_Dplus", "thr_D", "thr_Dplus"]].isna().sum().sum())
            DEF = load_defs(year, s)
            thr_ok = all((R.thr_D == DEF["D"].thr).all() for _ in [0]) and (R.thr_Dplus == DEF["Dp"].thr).all()
            overlap = len(ref & frozenset(D.seed(year, s).pos))
            ok = all(v == ref for v in sets.values()) and ref == p_ref and n_nan == 0 and thr_ok and overlap == 0 \
                and len(sets) == 10
            d2.append({"dataset": year, "seed": s, "n_attack_files": len(sets), "rows_per_file": len(ref),
                       "same_pos_set_all_files_and_seeds": all(v == ref for v in sets.values()) and ref == p_ref,
                       "n_missing": n_nan, "thresholds_equal_saved": bool(thr_ok), "overlap_with_draw1": overlap,
                       "ok": bool(ok)})
            if not ok:
                fail.append(f"draw2 {year} seed {s} inconsistent")
    # b subset
    bs = []
    for year in YEARS:
        p_ref = None
        for s in OLD:
            sd = RESULTS / "stage9" / "adaptive_bsubset" / year / f"seed{s}"
            B = [pd.read_parquet(sd / f"rows_B_b_{t}.parquet") for t in TAGS]
            base_s = pd.read_parquet(sd / "rows_base.parquet")
            full = pd.read_parquet(RESULTS / "stage9" / "adaptive" / year / f"seed{s}" / "rows_base.parquet")
            ref = frozenset(B[0].pos)
            p_ref = p_ref or ref
            m = base_s.merge(full, on=["attack", "pos"], suffixes=("", "_full"))
            # outcome-level equality (flip and below-threshold indicator of every detector); score differences reported
            dets = ["D", "Dplus", "b"] + CONTROLS
            eq = len(m) == len(base_s) and (m.flipped == m.flipped_full).all() and all(
                ((m[f"score_{k}"] < m[f"thr_{k}"]) == (m[f"score_{k}_full"] < m[f"thr_{k}_full"])).all() and
                (m[f"thr_{k}"] == m[f"thr_{k}_full"]).all() for k in dets)
            sd_ = {k: np.abs(m[f"score_{k}"] - m[f"score_{k}_full"]) for k in dets}
            max_diff = max(float(v.max()) for v in sd_.values())
            n_diff = {k: int((v > 1e-9).sum()) for k, v in sd_.items() if (v > 1e-9).any()}
            per_class = B[0].groupby("class").size().to_dict()
            n_nan = int(sum(b[["flipped", "score_b", "thr_b"]].isna().sum().sum() for b in B))
            DEFc = None
            ok = all(frozenset(b.pos) == ref for b in B) and ref == p_ref and set(base_s.pos) == set(ref) and eq \
                and n_nan == 0 and all(v == 50 for v in per_class.values()) and len(per_class) == 7
            bs.append({"dataset": year, "seed": s, "rows_per_setting": len(ref), "per_class": json.dumps(per_class),
                       "same_pos_all_settings_and_seeds": all(frozenset(b.pos) == ref for b in B) and ref == p_ref,
                       "rows_base_subset_outcomes_equal_full_rows_base": bool(eq),
                       "max_abs_score_diff_vs_full": max_diff, "rows_score_diff_gt_1e-9": json.dumps(n_diff),
                       "n_missing": n_nan,
                       "thr_b_constant": bool(all(b.thr_b.nunique() == 1 for b in B)), "ok": bool(ok)})
            if not ok:
                fail.append(f"bsubset {year} seed {s} inconsistent")
    return (pd.DataFrame(cnt), pd.DataFrame(nan_rows), pd.DataFrame(thr_rows), pd.DataFrame(set_rows),
            pd.DataFrame(d2), pd.DataFrame(bs), fail)


# ---------------------------------------------------------------- A0: regression check on seeds 0 to 2

def part_a0(D):
    from src_rev2.stage9b_dplus_adaptive import boot_diff
    pub = pd.read_csv(OLD_RESULTS / "stage9" / "a8x" / "summary_union.csv")
    lab = "headline: D A1+A6x3, D+ A1+A8x x3"
    rows, ok = [], True
    for year in YEARS:
        R = pd.concat([D.seed(year, s) for s in OLD], ignore_index=True)
        Rv = R[R.pos.isin(ca.keep_pos(year, "V1"))]
        U = pd.concat([ca.union(Rv, "D", ["A1"] + A6N).rename("D"), ca.union(Rv, "Dplus", ["A1"] + A8XN).rename("Dplus")],
                      axis=1).reset_index()
        for sl, sd in [(f"seed {q}", [q]) for q in OLD] + [("pooled", OLD)]:
            u = U[U.seed.isin(sd)]
            rng = np.random.default_rng(zlib.crc32(f"{year}|V1|{lab}|{sl}".encode()))
            lo, hi = boot_diff(u.D.to_numpy(), u.Dplus.to_numpy(), u.seed.to_numpy(), 1000, rng)
            d = u.Dplus.mean() - u.D.mean()
            p = pub[(pub.year.astype(str) == year) & (pub.rowset == "V1") & (pub.union == lab) & (pub.seeds == sl)].iloc[0]
            exact = all(abs(a - b) < 1e-12 for a, b in ((d, p.Dplus_minus_D), (lo, p.lo), (hi, p.hi),
                                                       (u.D.mean(), p.undet_D), (u.Dplus.mean(), p.undet_Dplus))) \
                and len(u) == p.n_rows
            pv, pp, pci = PUBLISHED[year]
            want = pv[OLD.index(int(sl.split()[1]))] if sl != "pooled" else pp
            rounded = round(d, 3) == want and (sl != "pooled" or (round(lo, 3), round(hi, 3)) == pci)
            ok &= exact and rounded
            rows.append({"dataset": year, "seeds": sl, "n_rows": len(u), "undet_D": u.D.mean(),
                         "undet_Dplus": u.Dplus.mean(), "delta": d, "boot_lo": lo, "boot_hi": hi,
                         "published_file_delta": p.Dplus_minus_D, "published_file_lo": p.lo, "published_file_hi": p.hi,
                         "published_text": f"{want:+.3f}" + (f" [{pci[0]:+.3f}, {pci[1]:+.3f}]" if sl == "pooled" else ""),
                         "equal_to_file_1e-12": exact, "equal_to_published_rounded": rounded})
    return pd.DataFrame(rows), ok


# ---------------------------------------------------------------- A: headline over 10 seeds

def keep_sets(year, rule):
    if rule == "primary":
        return {s: (None if s in OLD else set(a.index[a.clean_correct])) for s, a in
                ((s, a1only_correct(year, s)) for s in SEEDS10)}
    inter = None
    for s in SEEDS10:
        a = a1only_correct(year, s)
        if a is not None:
            c = set(a.index[a.clean_correct])
            inter = c if inter is None else inter & c
    return {s: inter for s in SEEDS10}


def part_a(D, n_boot):
    unions = [HEAD, ("secondary: D faces A1+A6x x3", ["A1"] + A6XN, ["A1"] + A8XN),
              ("secondary: stand-in, D+ faces A1+A8 x3", ["A1"] + A6N, ["A1"] + A8N)]
    head, per_rows, comp, excl = [], [], [], []
    for year in YEARS:
        rs = {s: D.seed(year, s) for s in SEEDS10}
        for rv in ("V1", "V0"):
            P = sorted(set(rs[0].pos) & ca.keep_pos(year, rv))
            for rule in ("primary", "intersection_10_seeds"):
                keep = keep_sets(year, rule)
                for name, nD, nP in unions:
                    if rv == "V0" and name != "headline":
                        continue
                    UD, UP = matrices(rs, P, SEEDS10, nD, nP, keep)
                    M = UP - UD
                    key = f"rev2final|A|{year}|{rv}|{rule}|{name}"
                    rec, per = summarise(M, n_boot, key, 10)
                    head.append({"dataset": year, "rowset": rv, "row_rule": rule, "union": name,
                                 "undet_D_seed_mean": float(np.nanmean(UD, 1).mean()),
                                 "undet_Dplus_seed_mean": float(np.nanmean(UP, 1).mean()), **rec})
                    for i, s in enumerate(SEEDS10):
                        per_rows.append({"dataset": year, "rowset": rv, "row_rule": rule, "union": name, "seed": s,
                                         "n_rows": int(np.isfinite(M[i]).sum()), "undet_D": np.nanmean(UD[i]),
                                         "undet_Dplus": np.nanmean(UP[i]), "delta": per[i]})
                    if name == "headline":
                        comp.append({"dataset": year, "rowset": rv, "row_rule": rule,
                                     "note": "complete rows only (= rows retained by all 10 seeds)", **var_components(M)})
            # exclusion counts (decision 3)
            for s in SEEDS10:
                a = a1only_correct(year, s)
                cls = rs[s].drop_duplicates("pos").set_index("pos")["class"]
                for cn in COMMON:
                    pc = [p for p in P if cls[p] == cn]
                    drop = 0 if a is None else int((~a.loc[pc, "clean_correct"]).sum())
                    excl.append({"dataset": year, "rowset": rv, "seed": s, "class": cn, "source_rows": len(pc),
                                 "dropped_misclassified": drop, "retained": len(pc) - drop})
    return pd.DataFrame(head), pd.DataFrame(per_rows), pd.DataFrame(comp), pd.DataFrame(excl)


# ---------------------------------------------------------------- B: second draw

def boot_diff_draws(M1, M2, n_boot, key):
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    out = []

    def rep(M, b):
        S, R = M.shape
        W, Z = np.isfinite(M).astype(float), np.nan_to_num(M)
        cr = np.stack([np.bincount(rng.integers(0, R, R), minlength=R) for _ in range(b)]).astype(float)
        return ((cr @ Z.T) / (cr @ W.T)).mean(1)

    for b0 in range(0, n_boot, 500):
        b = min(500, n_boot - b0)
        out.append(rep(M2, b) - rep(M1, b))
    c = np.concatenate(out)
    return float(np.percentile(c, 2.5)), float(np.percentile(c, 97.5))


def part_b(D, n_boot):
    tab, per_rows, cls_rows, agr = [], [], [], []
    for year in YEARS:
        r1 = {s: D.seed(year, s) for s in OLD}
        r2 = {s: draw2_rows(year, s) for s in OLD}
        v1 = ca.keep_pos(year, "V1")
        P1 = sorted(set(r1[0].pos) & v1)
        P2 = sorted(set(r2[0].pos) & v1)
        c1 = r1[0].drop_duplicates("pos").set_index("pos")["class"]
        c2 = r2[0].drop_duplicates("pos").set_index("pos")["class"]
        classes2 = sorted(set(c2.loc[P2]))
        P1l = [p for p in P1 if c1[p] in classes2]
        Ms = {}
        for lab, rs, P, cl in (("draw 1 (ranks 0-149), all classes", r1, P1, c1),
                               ("draw 1 (ranks 0-149), classes of draw 2", r1, P1l, c1),
                               ("draw 2 (ranks 150-299, Amendment 1)", r2, P2, c2)):
            UD, UP = matrices(rs, P, OLD, HEAD[1], HEAD[2])
            M = UP - UD
            Ms[lab] = M
            rec, per = summarise(M, n_boot, f"rev2final|B|{year}|V1|{lab}", 3)
            tab.append({"dataset": year, "rowset": "V1", "draw": lab, "undet_D_seed_mean": float(UD.mean(1).mean()),
                        "undet_Dplus_seed_mean": float(UP.mean(1).mean()),
                        "label": "second random sample of eligible rows" if lab.startswith("draw 2") else "",
                        "note_3_seeds": "3 seeds: t has 2 df; the crossed bootstrap has only 10 distinct seed multisets",
                        **rec})
            for i, s in enumerate(OLD):
                per_rows.append({"dataset": year, "draw": lab, "seed": s, "n_rows": M.shape[1],
                                 "undet_D": UD[i].mean(), "undet_Dplus": UP[i].mean(), "delta": per[i]})
            if lab.endswith("all classes") or lab.startswith("draw 2"):
                pc = np.array([cl[p] for p in P])
                for cn in sorted(set(pc)):
                    m = pc == cn
                    cls_rows.append({"dataset": year, "draw": lab, "class": cn, "rows_per_seed": int(m.sum()),
                                     "undet_D": UD[:, m].mean(), "undet_Dplus": UP[:, m].mean(),
                                     "delta": (UP[:, m] - UD[:, m]).mean(),
                                     "delta_per_seed": " / ".join(f"{x:+.3f}" for x in (UP[:, m] - UD[:, m]).mean(1))})
        M1, M2 = Ms["draw 1 (ranks 0-149), classes of draw 2"], Ms["draw 2 (ranks 150-299, Amendment 1)"]
        d1, d2 = M1.mean(1), M2.mean(1)
        key = f"rev2final|B|{year}|V1|draw2_minus_draw1"
        lo, hi = boot_diff_draws(M1, M2, n_boot, key)
        m, tlo, thi = ca.tint(d2 - d1)
        agr.append({"dataset": year, "rowset": "V1", "comparison": "draw 2 minus draw 1 (classes of draw 2)",
                    "draw1_per_seed": " / ".join(f"{x:+.3f}" for x in d1),
                    "draw2_per_seed": " / ".join(f"{x:+.3f}" for x in d2),
                    "diff_per_seed": " / ".join(f"{x:+.3f}" for x in d2 - d1), "mean_diff": m,
                    "seed_t_lo": tlo, "seed_t_hi": thi, "t_df": 2, "cond_rows_lo": lo, "cond_rows_hi": hi,
                    "rng_key": key, "n_boot": n_boot,
                    "same_sign_seeds": int((np.sign(d1) == np.sign(d2)).sum()),
                    "sign_of_mean_equal": bool(np.sign(d1.mean()) == np.sign(d2.mean())),
                    "pooled_300_rows": "not computed: decision 5 does not provide for pooling"})
    return pd.DataFrame(tab), pd.DataFrame(per_rows), pd.DataFrame(cls_rows), pd.DataFrame(agr)


# ---------------------------------------------------------------- C: control b subset

def part_c(D, n_boot):
    rates, uni, diffs = [], [], []
    for year in YEARS:
        rs, sub = {}, None
        for s in OLD:
            sd = RESULTS / "stage9" / "adaptive_bsubset" / year / f"seed{s}"
            B = [pd.read_parquet(sd / f"rows_B_b_{t}.parquet") for t in TAGS]
            sub = sorted(B[0].pos)
            full_base = pd.read_parquet(RESULTS / "stage9" / "adaptive" / year / f"seed{s}" / "rows_base.parquet")
            ctl = [pd.read_parquet(RESULTS / "stage9" / "adaptive" / year / f"seed{s}" / f"rows_B_{k}_{t}.parquet")
                   for k in CONTROLS for t in TAGS]
            other = D.seed(year, s)
            other = other[other.attack.isin(A8XN + A8N)]
            cols = ["seed", "attack", "pos", "class", "flipped"] + [f"score_{k}" for k in ["D", "Dplus", "b"] + CONTROLS] \
                + [f"thr_{k}" for k in ["D", "Dplus", "b"] + CONTROLS]
            rs[s] = pd.concat([full_base[cols]] + [b[cols] for b in B] + [c[cols] for c in ctl] +
                              [other], ignore_index=True)
            for rv in ("V1", "V0"):
                kp = ca.keep_pos(year, rv)
                for t, b in zip(TAGS, B):
                    bb = b[b.pos.isin(kp)]
                    rates.append({"dataset": year, "rowset": rv, "seed": s, "setting": t, "attack": f"B_b_{t}",
                                  "n_rows": len(bb), "success": bb.flipped.mean(),
                                  "succ_undet_b": (bb.flipped & (bb.score_b < bb.thr_b)).mean(),
                                  "label": "b subset (first 50 rows per class), adaptive stand-in attacker of b"})
        defs = [("b adaptive: A1 + B_b x3", "b", ["A1"] + [f"B_b_{t}" for t in TAGS]),
                ("b non-adaptive (original): A1 + A6 x3", "b", ["A1"] + A6N),
                ("D: A1 + A6 x3", "D", ["A1"] + A6N),
                ("D+ stand-in (Table 5): A1 + A8 x3", "Dplus", ["A1"] + A8N),
                ("D+ exact: A1 + A8x x3", "Dplus", ["A1"] + A8XN)] + \
               [(f"{k} adaptive: A1 + B_{k} x3", k, ["A1"] + [f"B_{k}_{t}" for t in TAGS]) for k in CONTROLS]
        for rv in ("V1", "V0"):
            kp = ca.keep_pos(year, rv)
            for setname, P in (("subset", sorted(set(sub) & kp)), ("full set", sorted(set(rs[0].pos) & kp))):
                mats = {}
                for lab, det, names in defs:
                    if setname == "full set" and lab.startswith("b adaptive"):
                        continue
                    M = np.stack([union_pos(rs[s], det, names).reindex(P).to_numpy(float) for s in OLD])
                    if np.isnan(M).any():
                        raise SystemExit(f"STOP: part C {year} {lab}: missing rows")
                    mats[lab] = M
                    rec, per = summarise(M, n_boot, f"rev2final|C|{year}|{rv}|{setname}|{lab}", 3, crossed=False)
                    uni.append({"dataset": year, "rowset": rv, "set": setname, "union": lab, "detector": det,
                                "share_succ_undet_cell_pooled": rec["cell_pooled"], **rec,
                                "label": f"{setname}, n = {len(P)} rows per seed; seeds 0 to 2"})
                if setname == "subset":
                    A = mats["b adaptive: A1 + B_b x3"]
                    for lab in ["D: A1 + A6 x3", "D+ stand-in (Table 5): A1 + A8 x3", "D+ exact: A1 + A8x x3",
                                "b non-adaptive (original): A1 + A6 x3"]:
                        rec, per = summarise(A - mats[lab], n_boot, f"rev2final|C|{year}|{rv}|b_adaptive_minus|{lab}",
                                             3, crossed=False)
                        diffs.append({"dataset": year, "rowset": rv, "comparison": f"b adaptive minus {lab}", **rec,
                                      "label": f"subset, n = {len(P)} rows per seed; seeds 0 to 2; conditional"})
    return pd.DataFrame(rates), pd.DataFrame(uni), pd.DataFrame(diffs)


# ---------------------------------------------------------------- D: FPR

def part_d(D, n_boot):
    fa, fa_s = ca.part_a(SEEDS10)
    thr_rows, fpr_rows, delta_rows, delta_per = [], [], [], []
    thrs = {}
    for year in YEARS:
        for s in SEEDS10:
            DEF = load_defs(year, s)
            held = pd.read_parquet(RESULTS / "stage9" / "ablation" / year / f"seed{s}" / "neg_val_held.scores.parquet")
            feats = pd.concat([held[["msp", "margin", "mahalanobis_benign", "knn5_benign"]],
                               -held[[c for c in held.columns if c.startswith("cons_")]]], axis=1)
            N = pd.read_parquet(RESULTS / "stage9" / "ablation" / year / f"seed{s}" / "scores_neg_test_eps1.parquet")
            for det, key in (("D", "D"), ("Dplus", "Dp")):
                o = DEF[key]
                dec = o.decision(feats[o.cols].to_numpy())
                for f in ca.FPRS:
                    t = float(np.quantile(dec, 1 - f))
                    thrs[(year, s, det, f)] = t
                    rec = {"dataset": year, "seed": s, "detector": det, "fpr_target": f, "threshold": t,
                           "n_held_negatives": len(dec)}
                    if f == 0.05:
                        rec.update({"saved_threshold": o.thr, "abs_diff_vs_saved": abs(t - o.thr),
                                    "equal_to_saved": t == o.thr})
                    thr_rows.append(rec)
                    k, n = int((N[f"score_{det}"] >= t).sum()), len(N)
                    lo, hi = ca.cp(k, n)
                    fpr_rows.append({"dataset": year, "seed": s, "detector": det, "fpr_target": f, "n_test_negatives": n,
                                     "n_fp": k, "fpr": k / n, "cp_lo": lo, "cp_hi": hi})
        rs = {s: D.seed(year, s) for s in SEEDS10}
        P = sorted(set(rs[0].pos) & ca.keep_pos(year, "V1"))
        keep = keep_sets(year, "primary")
        for f in ca.FPRS:
            thr = {s: (thrs[(year, s, "D", f)], thrs[(year, s, "Dplus", f)]) for s in SEEDS10}
            UD, UP = matrices(rs, P, SEEDS10, ["A1"] + A6XN, ["A1"] + A8XN, keep, thr)
            M = UP - UD
            rec, per = summarise(M, n_boot, f"rev2final|D|{year}|V1|primary|fpr{f}", 10)
            delta_rows.append({"dataset": year, "rowset": "V1", "row_rule": "primary", "fpr_target": f,
                               "union": "D: A1 + A6x x3; D+: A1 + A8x x3", "label": LAB_B,
                               "undet_D_seed_mean": float(np.nanmean(UD, 1).mean()),
                               "undet_Dplus_seed_mean": float(np.nanmean(UP, 1).mean()), **rec})
            for i, s in enumerate(SEEDS10):
                delta_per.append({"dataset": year, "fpr_target": f, "seed": s, "n_rows": int(np.isfinite(M[i]).sum()),
                                  "undet_D": np.nanmean(UD[i]), "undet_Dplus": np.nanmean(UP[i]), "delta": per[i]})
    fpr = pd.DataFrame(fpr_rows)
    summ = []
    for (year, det, f), g in fpr.groupby(["dataset", "detector", "fpr_target"]):
        m, lo, hi = ca.tint(g.fpr)
        K, N_ = int(g.n_fp.sum()), int(g.n_test_negatives.sum())
        plo, phi = ca.cp(K, N_)
        th = pd.DataFrame(thr_rows)
        th = th[(th.dataset == year) & (th.detector == det) & (th.fpr_target == f)].threshold
        summ.append({"dataset": year, "detector": det, "fpr_target": f, "n_seeds": len(g), "fpr_seed_mean": m,
                     "seed_t_lo": lo, "seed_t_hi": hi, "t_df": len(g) - 1, "fpr_seed_min": g.fpr.min(),
                     "fpr_seed_max": g.fpr.max(), "pooled_n": N_, "pooled_fp": K, "pooled_fpr": K / N_,
                     "pooled_cp_lo": plo, "pooled_cp_hi": phi, "threshold_min": th.min(), "threshold_max": th.max()})
    return fa, fa_s, pd.DataFrame(thr_rows), fpr, pd.DataFrame(summ), pd.DataFrame(delta_rows), pd.DataFrame(delta_per)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out", default=None, help="output folder (default results_rev2/cpu/final; a temp folder for tests)")
    a = ap.parse_args()
    global OUT
    if a.out:
        from pathlib import Path
        OUT = Path(a.out)
    import torch
    assert not torch.cuda.is_available() or not torch.cuda.is_initialized()
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise SystemExit("STOP: run with CUDA_VISIBLE_DEVICES= (empty)")
    OUT.mkdir(parents=True, exist_ok=True)
    T = {}
    t0 = time.time()
    D = Data()
    cnt, nan_rows, thr_rows, set_rows, d2, bs, fail = part_e(D)
    for df, nm in ((cnt, "E_row_counts.csv"), (nan_rows, "E_missing_values.csv"), (thr_rows, "E_thresholds.csv"),
                   (set_rows, "E_source_row_sets.csv"), (d2, "E_draw2_checks.csv"), (bs, "E_bsubset_checks.csv")):
        save(df, nm)
    T["E"] = time.time() - t0
    print(f"E: {len(fail)} failures ({T['E']:.0f} s)")
    if fail:
        save(pd.DataFrame({"failure": fail}), "E_FAILURES.csv")
        raise SystemExit("STOP: quality checks failed:\n" + "\n".join(fail[:50]))
    t1 = time.time()
    a0, ok = part_a0(D)
    save(a0, "A0_regression_check_seeds0-2.csv")
    T["A0"] = time.time() - t1
    print(a0[["dataset", "seeds", "delta", "boot_lo", "boot_hi", "published_text", "equal_to_file_1e-12",
              "equal_to_published_rounded"]].to_string())
    if not ok:
        raise SystemExit("STOP: regression check on seeds 0 to 2 does not reproduce the published numbers")
    for part, fn, names in (
            ("A", lambda: part_a(D, a.boot), ["A_headline.csv", "A_per_seed.csv", "A_variance_components.csv",
                                              "A_exclusions_per_seed_class.csv"]),
            ("B", lambda: part_b(D, a.boot), ["B_second_draw.csv", "B_second_draw_per_seed.csv",
                                              "B_second_draw_per_class.csv", "B_draw_agreement.csv"]),
            ("C", lambda: part_c(D, a.boot), ["C_bsubset_rates.csv", "C_bsubset_unions.csv",
                                              "C_bsubset_differences.csv"]),
            ("D", lambda: part_d(D, a.boot), ["D_fpr5_all_detectors_per_seed.csv", "D_fpr5_all_detectors_summary.csv",
                                              "D_thresholds_targets.csv", "D_fpr_targets_per_seed.csv",
                                              "D_fpr_targets_summary.csv", "D_delta_at_targets.csv",
                                              "D_delta_at_targets_per_seed.csv"])):
        t1 = time.time()
        for df, nm in zip(fn(), names):
            save(df, nm)
        T[part] = time.time() - t1
        print(f"{part}: written {names} ({T[part]:.0f} s)")
    inp = pd.DataFrame([{"file": p, "md5": md5(p), "bytes": os.path.getsize(p)} for p in sorted(INPUTS)])
    save(inp, "E_input_md5.csv")
    meta = {"n_boot": a.boot, "seconds": T, "total_seconds": time.time() - t0, "n_input_files": len(inp),
            "written": WRITTEN}
    p = OUT / "RUN_META.json"
    if os.path.exists(os.fspath(p)):
        raise SystemExit(f"STOP: {p} exists")
    p.write_text(json.dumps(meta, indent=2), encoding="ascii")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

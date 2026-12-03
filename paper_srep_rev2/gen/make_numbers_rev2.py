# Macros of revision 2 (Task 59): writes paper_srep_rev2/generated/numbers_rev2.tex (one \newcommand per number, all
# read from result files), numbers_rev2_index.json and numbers_rev2_index.md (macro, value, source file, selection),
# and srep_numbers.tex (numbering of the display items and Supplementary items, from rev2_common.py).
# Sources: results_rev2/cpu/final/*.csv (Task 58 and the Task 59 extension), results_rev2/cpu/d_eligible_share.csv
# (Task 55) and the run records of results_rev2/stage9/adaptive_bsubset. Read-only on every result folder.
#
# Usage (from the project root): .venv\Scripts\python.exe -B paper_srep_rev2\gen\make_numbers_rev2.py
import json

import numpy as np
import pandas as pd
from scipy import stats

import rev2_common as R
from rev2_common import FINAL, YR, S, ci, intc, pct, sval, fmt, seedphrase, NUMWORD

MAC = {}


def add(name, value, src, how):
    assert name.isalpha(), name
    assert name not in MAC, name
    MAC[name] = {"value": str(value), "source": R.rel(src), "selection": how}


def em(v):
    return f"\\ensuremath{{{v}}}"


def csv(name):
    return pd.read_csv(FINAL / name)


def one(df, **f):
    x = df
    for k, v in f.items():
        x = x[x[k].astype(str) == str(v)]
    assert len(x) == 1, (f, len(x))
    return x.iloc[0]


def stat_macros(prefix, r, src, how, crossed=True):
    # point (seed mean), crossed bootstrap, seed t, conditional, counts
    add(prefix, em(sval(r.seed_mean)), src, how + "; seed_mean")
    add(prefix + "Abs", em(fmt(abs(r.seed_mean))), src, how + "; |seed_mean|")
    if crossed:
        add(prefix + "CI", em(ci(r.crossed_boot_lo, r.crossed_boot_hi)), src, how + "; crossed_boot_lo/hi")
    add(prefix + "T", em(ci(r.seed_t_lo, r.seed_t_hi)), src, how + "; seed_t_lo/hi")
    add(prefix + "Cond", em(ci(r.cond_rows_lo, r.cond_rows_hi)), src, how + "; cond_rows_lo/hi")
    add(prefix + "Above", int(r.n_seeds_above_0), src, how + "; n_seeds_above_0")
    add(prefix + "Below", int(r.n_seeds_below_0), src, how + "; n_seeds_below_0")
    add(prefix + "Equal", int(r.n_seeds_equal_0), src, how + "; n_seeds_equal_0")


def tint(v):
    v = np.asarray(v, float)
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    h = stats.t.ppf(0.975, len(v) - 1) * se
    return m, m - h, m + h


def part_a():
    f = FINAL / "A_headline.csv"
    A = pd.read_csv(f)
    P = pd.read_csv(FINAL / "A_per_seed.csv")
    h = one(A, dataset=2017, rowset="V1", row_rule="primary", union="headline")
    add("nSeedsAll", int(h.n_seeds), f, "A_headline n_seeds")
    add("nSeedsAllWord", NUMWORD[int(h.n_seeds)], f, "A_headline n_seeds in words")
    add("rvTdf", int(h.t_df), f, "A_headline t_df")
    add("rvBoot", intc(h.n_boot), f, "A_headline n_boot")
    seeds_all = sorted(P.seed.unique())
    old = sorted(pd.read_csv(FINAL / "C_bsubset_rates.csv").seed.unique())
    new = [s for s in seeds_all if s not in old]
    add("nSeedsOld", len(old), FINAL / "C_bsubset_rates.csv", "number of seeds of the b subset (seeds 0 to 2)")
    add("nSeedsOldWord", NUMWORD[len(old)], FINAL / "C_bsubset_rates.csv", "same, in words")
    add("nSeedsNew", len(new), FINAL / "A_per_seed.csv", "seeds of A_per_seed not in the b subset")
    add("rvSeedsOld", seedphrase(old), FINAL / "C_bsubset_rates.csv", "seed list of the b subset")
    add("rvSeedsNew", seedphrase(new), FINAL / "A_per_seed.csv", "seeds 3 to 9")
    add("rvSeedsAll", seedphrase(seeds_all), FINAL / "A_per_seed.csv", "all seeds")
    for yr in R.YEARS:
        Y = YR[yr]
        for rv, rvn in (("V1", "Vone"), ("V0", "Vzero")):
            r = one(A, dataset=yr, rowset=rv, row_rule="primary", union="headline")
            how = f"dataset {yr}, rowset {rv}, row_rule primary, union headline"
            stat_macros(f"rvHead{rvn}{Y}", r, f, how)
            add(f"rvHead{rvn}{Y}D", em(fmt(r.undet_D_seed_mean)), f, how + "; undet_D_seed_mean")
            add(f"rvHead{rvn}{Y}Dplus", em(fmt(r.undet_Dplus_seed_mean)), f, how + "; undet_Dplus_seed_mean")
            add(f"rvHead{rvn}{Y}Pooled", em(sval(r.cell_pooled)), f, how + "; cell_pooled")
            add(f"rvHead{rvn}{Y}SD", em(fmt(r.seed_sd)), f, how + "; seed_sd")
            ps = P[(P.dataset.astype(str) == yr) & (P.rowset == rv) & (P.row_rule == "primary") & (P.union == "headline")]
            add(f"rvHead{rvn}{Y}Min", em(sval(ps.delta.min())), FINAL / "A_per_seed.csv", how + "; min delta over seeds")
            add(f"rvHead{rvn}{Y}Max", em(sval(ps.delta.max())), FINAL / "A_per_seed.csv", how + "; max delta over seeds")
            if rv == "V1":
                add(f"rvHeadD{Y}Min", em(fmt(ps.undet_D.min())), FINAL / "A_per_seed.csv", how + "; min undet_D")
                add(f"rvHeadD{Y}Max", em(fmt(ps.undet_D.max())), FINAL / "A_per_seed.csv", how + "; max undet_D")
                add(f"rvHeadRows{Y}", intc(r.n_rows_fixed_set), f, how + "; n_rows_fixed_set")
        r = one(A, dataset=yr, rowset="V1", row_rule="intersection_10_seeds", union="headline")
        how = f"dataset {yr}, V1, row_rule intersection_10_seeds, headline"
        add(f"rvHeadInter{Y}", em(sval(r.seed_mean)), f, how + "; seed_mean")
        add(f"rvHeadInter{Y}CI", em(ci(r.crossed_boot_lo, r.crossed_boot_hi)), f, how + "; crossed_boot_lo/hi")
        rows = [int(x) for x in str(r.rows_per_seed).split()]
        assert len(set(rows)) == 1
        add(f"rvInterRows{Y}", intc(rows[0]), f, how + "; rows_per_seed")
        r = one(A, dataset=yr, rowset="V1", row_rule="primary", union="secondary: stand-in, D+ faces A1+A8 x3")
        how = f"dataset {yr}, V1, primary, stand-in row"
        stat_macros(f"rvStandin{Y}", r, f, how)
        add(f"rvStandin{Y}Dplus", em(fmt(r.undet_Dplus_seed_mean)), f, how + "; undet_Dplus_seed_mean")
        r = one(A, dataset=yr, rowset="V1", row_rule="primary", union="secondary: D faces A1+A6x x3")
        stat_macros(f"rvAsixX{Y}", r, f, f"dataset {yr}, V1, primary, D faces A1+A6x x3")
        # A6x against A6 for D: per-seed undetected shares of D in the two rows
        a = P[(P.dataset.astype(str) == yr) & (P.union == "headline")].set_index(["rowset", "row_rule", "seed"]).undet_D
        b = P[(P.dataset.astype(str) == yr) & (P.union == "secondary: D faces A1+A6x x3")] \
            .set_index(["rowset", "row_rule", "seed"]).undet_D
        d = (a.reindex(b.index) - b).abs().max()
        add(f"rvAsixXMaxAbs{Y}", em(fmt(d)), FINAL / "A_per_seed.csv",
            f"{yr}: max over seeds and row rules of |undet_D(A6) - undet_D(A6x)|")
        # derived contrast: undet D+ under A8x minus under A8 (headline minus stand-in rows, per seed)
        hp = P[(P.dataset.astype(str) == yr) & (P.rowset == "V1") & (P.row_rule == "primary") &
               (P.union == "headline")].set_index("seed").undet_Dplus
        sp = P[(P.dataset.astype(str) == yr) & (P.rowset == "V1") & (P.row_rule == "primary") &
               (P.union == "secondary: stand-in, D+ faces A1+A8 x3")].set_index("seed").undet_Dplus
        c = (hp - sp.reindex(hp.index)).to_numpy()
        m, lo, hi = tint(c)
        how = f"{yr} V1 primary: per seed undet_Dplus(headline) - undet_Dplus(stand-in), A_per_seed"
        add(f"rvContrast{Y}", em(sval(m)), FINAL / "A_per_seed.csv", how + "; mean")
        add(f"rvContrast{Y}T", em(ci(lo, hi)), FINAL / "A_per_seed.csv", how + "; seed t interval")
        add(f"rvContrast{Y}Above", int((c > 0).sum()), FINAL / "A_per_seed.csv", how + "; seeds above 0")
        add(f"rvContrast{Y}Below", int((c < 0).sum()), FINAL / "A_per_seed.csv", how + "; seeds below 0")
        add(f"rvContrast{Y}Equal", int((c == 0).sum()), FINAL / "A_per_seed.csv", how + "; seeds equal to 0")
    f = FINAL / "A_variance_components.csv"
    V = pd.read_csv(f)
    for yr in R.YEARS:
        r = one(V, dataset=yr, rowset="V1", row_rule="primary")
        add(f"rvSeedShare{YR[yr]}", pct(r.share_seed), f, f"{yr} V1 primary; share_seed in percent")
    f = FINAL / "A_exclusions_per_seed_class.csv"
    E = pd.read_csv(f)
    E = E[E.rowset == "V1"]
    names = {"dos_goldeneye": "DoS GoldenEye", "webattack": "web attack", "dos_slowloris": "DoS Slowloris",
             "bot": "Bot", "ddos": "DDoS", "dos_hulk": "DoS Hulk", "ssh_patator": "SSH-Patator"}
    for yr in R.YEARS:
        e = E[E.dataset.astype(str) == yr]
        d = e[e.dropped_misclassified > 0]
        add(f"rvExclRows{YR[yr]}", int(d.dropped_misclassified.sum()), f, f"{yr} V1: sum of dropped_misclassified")
        add(f"rvExclSeeds{YR[yr]}", seedphrase(sorted(d.seed.unique())), f, f"{yr} V1: seeds with a dropped row")
        cl = [names[c] for c in sorted(d["class"].unique())]
        add(f"rvExclClasses{YR[yr]}", " and ".join(cl), f, f"{yr} V1: classes with a dropped row")
        sl = e[e["class"] == "dos_slowloris"].dropped_misclassified.sum()
        add(f"rvExclSlowloris{YR[yr]}", int(sl), f, f"{yr} V1: dropped DoS Slowloris rows over seeds")


def part_b():
    f = FINAL / "B_second_draw.csv"
    B = pd.read_csv(f)
    G = pd.read_csv(FINAL / "B_draw_agreement.csv")
    C = pd.read_csv(FINAL / "B_second_draw_per_class.csv")
    for yr in R.YEARS:
        Y = YR[yr]
        d2 = one(B, dataset=yr, draw="draw 2 (ranks 150-299, Amendment 1)")
        d1 = one(B, dataset=yr, draw="draw 1 (ranks 0-149), classes of draw 2")
        d0 = one(B, dataset=yr, draw="draw 1 (ranks 0-149), all classes")
        how = f"{yr} draw 2"
        add(f"rvDrawTwo{Y}", em(sval(d2.seed_mean)), f, how + "; seed_mean")
        add(f"rvDrawTwo{Y}Cond", em(ci(d2.cond_rows_lo, d2.cond_rows_hi)), f, how + "; cond_rows_lo/hi")
        add(f"rvDrawTwo{Y}Rows", intc(d2.n_rows_fixed_set), f, how + "; n_rows_fixed_set")
        add(f"rvDrawTwo{Y}Seeds", em(" / ".join(x for x in str(d2.per_seed).split(" / "))), f, how + "; per_seed")
        add(f"rvDrawOneLike{Y}", em(sval(d1.seed_mean)), f, f"{yr} draw 1, classes of draw 2; seed_mean")
        add(f"rvDrawOneLike{Y}Seeds", em(str(d1.per_seed)), f, f"{yr} draw 1, classes of draw 2; per_seed")
        add(f"rvDrawOneLike{Y}Rows", intc(d1.n_rows_fixed_set), f, f"{yr} draw 1 like for like; rows")
        add(f"rvDrawOneAll{Y}", em(sval(d0.seed_mean)), f, f"{yr} draw 1, all classes; seed_mean")
        g = one(G, dataset=yr)
        how = f"B_draw_agreement {yr}"
        add(f"rvDrawDiff{Y}", em(sval(g.mean_diff)), FINAL / "B_draw_agreement.csv", how + "; mean_diff")
        add(f"rvDrawDiff{Y}Cond", em(ci(g.cond_rows_lo, g.cond_rows_hi)), FINAL / "B_draw_agreement.csv",
            how + "; cond_rows_lo/hi")
        add(f"rvDrawDiff{Y}T", em(ci(g.seed_t_lo, g.seed_t_hi)), FINAL / "B_draw_agreement.csv", how + "; seed_t")
        add(f"rvDrawSameSign{Y}", str(g.same_sign_seeds).split(" ")[0], FINAL / "B_draw_agreement.csv",
            how + "; same_sign_seeds (count)")
    sl = C[(C.dataset.astype(str) == "2018") & C.draw.str.startswith("draw 2") & (C["class"] == "dos_slowloris")]
    add("rvDrawTwoSlowlorisEighteen", intc(sl.rows_per_seed.iloc[0]), FINAL / "B_second_draw_per_class.csv",
        "2018 draw 2 DoS Slowloris rows_per_seed")
    ss = C[(C.dataset.astype(str) == "2017") & (C["class"] == "ssh_patator")]
    add("rvDrawSshOne", em(sval(ss[ss.draw.str.startswith("draw 1")].delta.iloc[0])),
        FINAL / "B_second_draw_per_class.csv", "2017 SSH-Patator draw 1 delta")
    add("rvDrawSshTwo", em(sval(ss[ss.draw.str.startswith("draw 2")].delta.iloc[0])),
        FINAL / "B_second_draw_per_class.csv", "2017 SSH-Patator draw 2 delta")


def part_c():
    f = FINAL / "C_bsubset_unions.csv"
    U = pd.read_csv(f)
    Dd = pd.read_csv(FINAL / "C_bsubset_differences.csv")
    Rr = pd.read_csv(FINAL / "C_bsubset_rates.csv")
    lab = {"b adaptive: A1 + B_b x3": "BAdapt", "b non-adaptive (original): A1 + A6 x3": "BScored",
           "D: A1 + A6 x3": "D", "D+ stand-in (Table 5): A1 + A8 x3": "DplusStandin",
           "D+ exact: A1 + A8x x3": "DplusExact"}
    for yr in R.YEARS:
        Y = YR[yr]
        for u, k in lab.items():
            r = one(U, dataset=yr, rowset="V1", set="subset", union=u)
            add(f"rvBsub{k}{Y}", em(fmt(r.seed_mean)), f, f"{yr} V1 subset {u}; seed_mean")
            add(f"rvBsub{k}{Y}Cond", em(ci(r.cond_rows_lo, r.cond_rows_hi)), f, f"{yr} V1 subset {u}; cond")
        r = one(U, dataset=yr, rowset="V1", set="subset", union="D: A1 + A6 x3")
        add(f"rvBsubRows{Y}", intc(r.n_rows_fixed_set), f, f"{yr} V1 subset; n_rows_fixed_set")
        r0 = one(U, dataset=yr, rowset="V0", set="subset", union="D: A1 + A6 x3")
        add(f"rvBsubRowsVzero{Y}", intc(r0.n_rows_fixed_set), f, f"{yr} V0 subset; n_rows_fixed_set")
        for comp, k in (("b adaptive minus D: A1 + A6 x3", "MinusD"),
                        ("b adaptive minus D+ exact: A1 + A8x x3", "MinusDplus"),
                        ("b adaptive minus D+ stand-in (Table 5): A1 + A8 x3", "MinusStandin"),
                        ("b adaptive minus b non-adaptive (original): A1 + A6 x3", "MinusScored")):
            r = one(Dd, dataset=yr, rowset="V1", comparison=comp)
            stat_macros(f"rvBsub{k}{Y}", r, FINAL / "C_bsubset_differences.csv", f"{yr} V1 {comp}", crossed=False)
        x = Rr[(Rr.dataset.astype(str) == yr) & (Rr.rowset == "V1")]
        g = x.groupby("setting").success.mean()
        add(f"rvBsubSucc{Y}Min", em(fmt(g.min())), FINAL / "C_bsubset_rates.csv", f"{yr} V1: min over settings of "
                                                                                  "the seed-mean success")
        add(f"rvBsubSucc{Y}Max", em(fmt(g.max())), FINAL / "C_bsubset_rates.csv", f"{yr} V1: max over settings")
    pc = {v for s in pd.read_csv(FINAL / "E_bsubset_checks.csv").per_class for v in json.loads(s).values()}
    assert len(pc) == 1
    add("rvBsubPerClass", pc.pop(), FINAL / "E_bsubset_checks.csv", "rows per class of the b subset (per_class)")
    # run record
    pil = {}
    for name, p in (("FailTwentyFive", R.BSUB / "2017" / "bpilot_chunk25_20261202_1609_failed.csv"),
                    ("FailTen", R.BSUB / "2017" / "bpilot_chunk10_20261202_1612_failed.csv"),
                    ("PassSeventeen", R.BSUB / "2017" / "bpilot_chunk25.csv"),
                    ("PassEighteen", R.BSUB / "2018" / "bpilot_chunk25.csv")):
        r = pd.read_csv(p).iloc[0]
        pil[name] = r
        add(f"rvPilot{name}Reserved", em(f"{r.max_reserved_gb:.2f}"), p, "max_reserved_gb")
        add(f"rvPilot{name}Shared", em(f"{r.shared_gb_max:.2f}"), p, "shared_gb_max")
        add(f"rvPilot{name}Chunk", int(r.chunk), p, "chunk")
    src = (R.ROOT / "src_rev2" / "stage9c_a8x.py").read_text(encoding="utf-8")
    line = [l for l in src.splitlines() if l.startswith("LIM_SHARED_GB, LIM_RESERVED_GB,")][0]
    names, vals = (x.split(",") for x in line.split("="))
    lim = {a.strip(): b.strip() for a, b in zip(names, vals)}
    for k, nm in (("LIM_SHARED_GB", "rvPilotLimShared"), ("LIM_RESERVED_GB", "rvPilotLimReserved"),
                  ("STOP_SHARED_GB", "rvPilotStopShared")):
        add(nm, em(lim[k]), R.ROOT / "src_rev2" / "stage9c_a8x.py", f"{k} (pilot gate, line {line!r})")
    rows, inv, runs = 0, 0, 0
    for p in sorted(R.BSUB.glob("*/seed*/rows_B_b_*.parquet")):
        x = pd.read_parquet(p)
        rows, inv, runs = rows + len(x), inv + int((~x.valid).sum()), runs + 1
    add("rvBsubRuns", runs, R.BSUB, "number of rows_B_b_*.parquet files")
    add("rvBsubRowsAll", intc(rows), R.BSUB, "rows over all rows_B_b_*.parquet files")
    add("rvBsubInvalid", inv, R.BSUB, "rows with valid False")
    g = [l for l in (R.ROOT / "src_rev2" / "stage9b_dplus_adaptive.py").read_text(encoding="utf-8").splitlines()
         if l.startswith("GS_M = ")]
    add("rvGsStandinSamples", int(g[0].split("=")[1]), R.ROOT / "src_rev2" / "stage9b_dplus_adaptive.py",
        "GS_M (GradientSHAP samples of the stand-in attacker of b)")
    u0 = U[(U.rowset == "V0") & (U.set == "subset")]
    add("rvBsubRowsPerSeed", intc(u0.n_rows_fixed_set.max()), f, "V0 subset n_rows_fixed_set (rows per seed)")
    m = pd.read_csv(R.BSUB / "memlog.csv")
    a = m[m.phase == "attack"]
    add("rvBsubAttackShared", em(f"{a.shared_gb.max():.2f}"), R.BSUB / "memlog.csv", "max shared_gb, phase attack")
    add("rvBsubAttackReserved", em(f"{a.reserved_gb.max():.2f}"), R.BSUB / "memlog.csv", "max reserved_gb, phase attack")
    t = [l for l in (R.BSUB / "log_attack.txt").read_text(encoding="utf-8").splitlines() if "finished attack in" in l]
    sec = float(t[-1].split("finished attack in")[1].split()[0])
    add("rvBsubHours", em(f"{sec / 3600:.1f}"), R.BSUB / "log_attack.txt", "finished attack in ... s, in hours")


def part_d():
    f = FINAL / "D_fpr_targets_summary.csv"
    T = pd.read_csv(f)
    targets = sorted(T.fpr_target.unique())
    lo, mid, hi = targets
    add("rvFprLow", pct(lo), f, "smallest fpr_target")
    add("rvFprMain", pct(mid), f, "middle fpr_target")
    add("rvFprHigh", pct(hi), f, "largest fpr_target")
    for yr in R.YEARS:
        Y = YR[yr]
        for det, k in (("D", "D"), ("Dplus", "Dplus")):
            for tg, tk in ((lo, "Low"), (mid, "Main"), (hi, "High")):
                r = one(T, dataset=yr, detector=det, fpr_target=tg)
                how = f"{yr} {det} target {tg}"
                add(f"rvFpr{tk}{k}{Y}", em(f"{r.pooled_fpr:.3f}"), f, how + "; pooled_fpr")
                add(f"rvFpr{tk}{k}{Y}CI", em(f"[{r.pooled_cp_lo:.3f}, {r.pooled_cp_hi:.3f}]"), f,
                    how + "; pooled_cp_lo/hi (Clopper-Pearson)")
        r = one(T, dataset=yr, detector="D", fpr_target=mid)
        add(f"rvFprNeg{Y}", intc(r.pooled_n), f, f"{yr} D 5%: pooled_n (test negatives over seeds)")
    f2 = FINAL / "D_fpr5_all_detectors_summary.csv"
    A = pd.read_csv(f2)
    r = one(A, dataset=2017, detector="D", negatives="non_flagged")
    add("rvFprNonflagDSeventeen", em(f"{r.pooled_fpr:.3f}"), f2, "2017 D non_flagged pooled_fpr")
    add("rvFprNonflagDSeventeenCI", em(f"[{r.pooled_cp_lo:.3f}, {r.pooled_cp_hi:.3f}]"), f2, "2017 D non_flagged CP")
    c = A[(A.negatives == "all") & ~A.detector.isin(["D", "Dplus"])]
    add("rvFprCtlMin", em(f"{c.pooled_fpr.min():.3f}"), f2, "min pooled_fpr of the controls, all negatives")
    add("rvFprCtlMax", em(f"{c.pooled_fpr.max():.3f}"), f2, "max pooled_fpr of the controls, all negatives")
    fs = FINAL / "D_fpr_targets_per_seed.csv"
    ps = pd.read_csv(fs)
    assert ps.n_test_negatives.nunique() == 1
    add("rvNegTestPerSeed", intc(ps.n_test_negatives.iloc[0]), fs, "n_test_negatives per seed")
    f3 = FINAL / "D_thresholds_targets.csv"
    H = pd.read_csv(f3)
    add("rvNegHeld", intc(H.n_held_negatives.iloc[0]), f3, "n_held_negatives")
    assert H.n_held_negatives.nunique() == 1
    h5 = H[np.isclose(H.fpr_target, mid)]
    add("rvThrEqual", int(h5.equal_to_saved.sum()), f3, "5% thresholds equal to the saved ones")
    add("rvThrAll", len(h5), f3, "5% thresholds checked")
    f4 = FINAL / "D_delta_at_targets.csv"
    X = pd.read_csv(f4)
    for yr in R.YEARS:
        for tg, tk in ((lo, "Low"), (hi, "High")):
            r = one(X, dataset=yr, fpr_target=tg)
            how = f"{yr} target {tg}"
            stat_macros(f"rvTarget{tk}{YR[yr]}", r, f4, how)
            add(f"rvTarget{tk}{YR[yr]}D", em(fmt(r.undet_D_seed_mean)), f4, how + "; undet_D_seed_mean")
            add(f"rvTarget{tk}{YR[yr]}Dplus", em(fmt(r.undet_Dplus_seed_mean)), f4, how + "; undet_Dplus_seed_mean")


def part_f():
    f = FINAL / "F_extension_summary.csv"
    Fx = pd.read_csv(f)
    sets = {"lam1": "LamOne", "lam100": "LamHundred", "norm_w0.5": "Norm"}
    for yr in R.YEARS:
        Y = YR[yr]
        for t, k in sets.items():
            r = Fx[(Fx.dataset.astype(str) == yr) & Fx.quantity.str.startswith(f"per setting {t}:")]
            assert len(r) == 1
            stat_macros(f"rvSet{k}{Y}", r.iloc[0], f, f"{yr} V1 per setting {t}")
        stat_macros(f"rvHeadVtwo{Y}", one(Fx, dataset=yr, rowset="V2", quantity="headline: D A1+A6 x3, D+ A1+A8x x3"),
                    f, f"{yr} V2 headline")
        for rv, rvn in (("V0", "Vzero"), ("V2", "Vtwo")):
            stat_macros(f"rvStandin{rvn}{Y}", one(Fx, dataset=yr, rowset=rv,
                                                  quantity="stand-in: D A1+A6 x3, D+ A1+A8 x3"), f, f"{yr} {rv} stand-in")
        r = one(Fx, dataset=yr, rowset="V1", quantity="unequal effort: D A1+A6 x3, D+ A1+A8 x3+A8x x3")
        stat_macros(f"rvUnequal{Y}", r, f, f"{yr} V1 unequal effort")
        r = one(Fx, dataset=yr, rowset="V1", quantity="paired TPR difference D+ minus D, A8x_lam1")
        stat_macros(f"rvTprAxOne{Y}", r, f, f"{yr} V1 paired TPR difference A8x_lam1")
        add(f"rvTprAxOne{Y}D", em(fmt(r.mean_D)), f, f"{yr} V1 A8x_lam1 mean TPR of D")
        add(f"rvTprAxOne{Y}Dplus", em(fmt(r.mean_Dplus)), f, f"{yr} V1 A8x_lam1 mean TPR of D+")
        x = Fx[(Fx.dataset.astype(str) == yr) & (Fx.kind == "tpr") & Fx.quantity.str.contains("A8x_")]
        add(f"rvTprAxMax{Y}", em(sval(x.seed_mean.max())), f, f"{yr} all row sets and A8x settings: max seed_mean")
        add(f"rvTprAxMin{Y}", em(sval(x.seed_mean.min())), f, f"{yr} all row sets and A8x settings: min seed_mean")
        add(f"rvTprAxNeg{Y}", int((x.seed_mean < 0).sum()), f, f"{yr}: A8x TPR differences with seed_mean below 0")
        add(f"rvTprAxCIBelow{Y}", int((x.crossed_boot_hi < 0).sum()), f,
            f"{yr}: A8x TPR differences whose crossed interval lies below 0")
        add(f"rvTprAxN{Y}", len(x), f, f"{yr}: number of A8x TPR differences (settings x row sets)")
        for rv, rvn in (("V0", "Vzero"), ("V1", "Vone"), ("V2", "Vtwo")):
            xr = x[x.rowset == rv]
            add(f"rvTprAxCIBelow{rvn}{Y}", int((xr.crossed_boot_hi < 0).sum()), f,
                f"{yr} {rv}: A8x settings whose crossed interval lies below 0")


def part_e():
    f = R.CPU / "d_eligible_share.csv"
    E = pd.read_csv(f)
    e = E[(E.dataset.astype(str) == "2017") & E.common_class]
    sl = e[e["class"] == "dos_slowloris"].iloc[0]
    add("rvEligSlowSeventeen", pct(sl.eligible_share, 1), f, "2017 dos_slowloris eligible_share")
    add("rvEligSlowSeventeenRows", intc(sl.correct_all_3_seeds), f, "2017 dos_slowloris correct_all_3_seeds")
    add("rvEligSlowSeventeenTest", intc(sl.test_rows), f, "2017 dos_slowloris test_rows")
    add("rvEligOtherMinSeventeen", pct(e[e["class"] != "dos_slowloris"].eligible_share.min(), 1), f,
        "2017 other common classes: min eligible_share")
    e8 = E[(E.dataset.astype(str) == "2018") & E.common_class]
    add("rvEligMinEighteen", pct(e8.eligible_share.min(), 1), f, "2018 common classes: min eligible_share")
    add("rvRandomOrderRows", intc(E.random_order_rows.max()), f, "random_order_rows (max: rows per class drawn)")
    k = pd.read_csv(R.CPU / "d_second_draw_counts.csv")
    add("rvDrawSize", intc(k.draw1_rows.max()), R.CPU / "d_second_draw_counts.csv", "draw1_rows (max over classes)")
    add("rvDrawTwoFirstRank", int(k.draw2_rank_min.min()), R.CPU / "d_second_draw_counts.csv", "draw2_rank_min (min)")
    add("rvDrawTwoLastRank", int(k.draw2_rank_max.max()), R.CPU / "d_second_draw_counts.csv", "draw2_rank_max (max)")


def numbering():
    lines = ["% Generated by paper_srep_rev2/gen/make_numbers_rev2.py from paper_srep_rev2/gen/rev2_common.py. Do not "
             "edit.", "% Numbering of the display items (main.tex) and of the Supplementary items (supplementary.tex)."]
    for i, (_, mac) in enumerate(S.MAIN_FIGURES, 1):
        lines.append(f"\\newcommand{{\\{mac}}}{{{i}}}")
    for i, (_, mac) in enumerate(S.MAIN_TABLES, 1):
        lines.append(f"\\newcommand{{\\{mac}}}{{{i}}}")
    for i, (_, mac, _) in enumerate(S.SUPP_NOTES, 1):
        lines.append(f"\\newcommand{{\\{mac}}}{{{i}}}")
    for i, (_, mac) in enumerate(S.SUPP_TABLES, 1):
        lines.append(f"\\newcommand{{\\{mac}}}{{S{i}}}")
    for i, (_, mac) in enumerate(S.SUPP_FIGURES, 1):
        lines.append(f"\\newcommand{{\\{mac}}}{{S{i}}}")
    (S.GEN / "srep_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote generated/srep_numbers.tex ({len(lines) - 2} numbering macros)")


def main():
    for fn in (part_a, part_b, part_c, part_d, part_f, part_e):
        fn()
    old = set()
    for line in (S.GEN / "numbers.tex").read_text(encoding="utf-8").splitlines():
        if line.startswith("\\newcommand{\\"):
            old.add(line.split("{\\", 1)[1].split("}", 1)[0])
    clash = sorted(set(MAC) & old)
    assert not clash, f"macro names already in numbers.tex: {clash}"
    lines = ["% Generated by paper_srep_rev2/gen/make_numbers_rev2.py. Do not edit. Every value is read from the file",
             "% named in numbers_rev2_index.json / numbers_rev2_index.md."]
    lines += [f"\\newcommand{{\\{k}}}{{{v['value']}}}" for k, v in MAC.items()]
    (S.GEN / "numbers_rev2.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (S.GEN / "numbers_rev2_index.json").write_text(json.dumps(MAC, indent=1), encoding="utf-8")
    md = ["| Macro | Value | Source file | Selection |", "|---|---|---|---|"]
    md += [f"| \\{k} | {v['value'].replace('|', '/')} | {v['source']} | {v['selection']} |" for k, v in MAC.items()]
    (S.GEN / "numbers_rev2_index.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote generated/numbers_rev2.tex ({len(MAC)} macros)")
    numbering()


if __name__ == "__main__":
    main()

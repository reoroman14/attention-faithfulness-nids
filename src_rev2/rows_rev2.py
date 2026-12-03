# src_rev2 (Task 55): per-seed attack rows for the equal-effort unions, for old and new seeds alike.
#
# base_rows_any(year, s): the A1 and A6 x 3 rows of seed s with the D and D_plus scores, on the 7 common classes.
#   Seeds 0 to 2: results/stage9/adaptive/{year}/seed{s}/rows_base.parquet (the published input of the unions).
#   New seeds (no Stage B rows_base): results_rev2/stage9/ablation/{year}/seed{s}/scores_eps1_{A1,A6_*}.parquet, the
#   Stage A scores written by src_rev2/stage9_dplus_ablation.py stageA. For seeds 0 to 2 both sources give the same
#   union indicators for D and D_plus (checked on the CPU in Task 55, results_rev2/cpu/check_base_rows.csv).
# draw2_rows(year, s, lo, hi): all rows of the second draw (A1, A6 x 3, A6x x 3 from a6x_draw2; A8x x 3 from a8x_draw2).
import pandas as pd

from src_rev2.rev2paths import RESULTS

COMMON = ["bot", "ddos", "dos_goldeneye", "dos_hulk", "dos_slowloris", "ssh_patator", "webattack"]
A6N = ["A6_lam1", "A6_lam100", "A6norm_w0.5"]
A8N = ["A8_lam1", "A8_lam100", "A8norm_w0.5"]
TAGS = ["lam1", "lam100", "norm_w0.5"]
A8XN = [f"A8x_{t}" for t in TAGS]
A6XN = [f"A6x_{t}" for t in TAGS]
COLS = ["seed", "attack", "pos", "class", "flipped", "score_D", "score_Dplus", "thr_D", "thr_Dplus"]
A8_DIR = {"2017": RESULTS / "stage6" / "strong", "2018": RESULTS / "stage7" / "stage7e"}


def base_rows_any(year, s, prefer="rows_base"):
    p = RESULTS / "stage9" / "adaptive" / year / f"seed{s}" / "rows_base.parquet"
    if prefer == "rows_base" and p.exists():
        return pd.read_parquet(p)
    parts = []
    for name in ["A1"] + A6N:
        d = pd.read_parquet(RESULTS / "stage9" / "ablation" / year / f"seed{s}" / f"scores_eps1_{name}.parquet")
        parts.append(d[d["class"].isin(COMMON)][COLS + ["eps"]])
    return pd.concat(parts, ignore_index=True)


def a8x_rows(year, s):
    return [pd.read_parquet(RESULTS / "stage9" / "a8x" / year / f"seed{s}" / f"rows_{n}.parquet") for n in A8XN]


def a6x_rows(year, s):
    return [pd.read_parquet(RESULTS / "stage9" / "a6x" / year / f"seed{s}" / f"rows_{n}.parquet") for n in A6XN]


def a8_rows(year, s, pos):
    out = []
    for nm in A8N:
        a8 = pd.read_parquet(A8_DIR[year] / f"seed{s}" / f"rows_eps1_{nm}.parquet")
        a8 = a8[a8.pos.isin(set(pos))][[c for c in COLS if c != "attack"]].copy()
        a8["attack"] = nm
        out.append(a8)
    return out


def seed_rows(year, s, with_a8=True, with_a6x=True):
    # Every row needed for the headline and its comparison unions of one seed (first draw).
    base = base_rows_any(year, s)
    R = [base] + a8x_rows(year, s)
    if with_a6x:
        R += a6x_rows(year, s)
    if with_a8:
        R += a8_rows(year, s, base.pos)
    return pd.concat([r[[c for c in COLS if c in r.columns]] for r in R], ignore_index=True)


def draw2_rows(year, s, lo=150, hi=300):
    d6 = RESULTS / "stage9" / f"a6x_draw2_r{lo}_{hi}" / year / f"seed{s}"
    d8 = RESULTS / "stage9" / f"a8x_draw2_r{lo}_{hi}" / year / f"seed{s}"
    R = [pd.read_parquet(d6 / f"rows_{n}.parquet") for n in ["A1"] + A6N + A6XN]
    R += [pd.read_parquet(d8 / f"rows_{n}.parquet") for n in A8XN]
    return pd.concat([r[COLS] for r in R], ignore_index=True)

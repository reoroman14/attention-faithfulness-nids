# Figures of revision 2 (Task 59), vector PDF in paper_srep_rev2/generated, in the style of paper/make_figures.py.
#   - f_pipeline (Figure 1): the study design of paper_v3/gen/make_figures_v3.pipeline with the seed counts of each part
#     read from the result files (FT-Transformer and the D / D+ comparison: all seeds; clean explanations, constrained
#     attacks and the controls: seeds 0 to 2), instead of the hard-coded "3 seeds".
#   - f_headline (Figure 2): D+ minus D under the equal-effort union (V1, eps 1) for the stand-in attacker A8 and the
#     exact-objective attacker A8x, per dataset: the per-seed differences (open marks, one per seed), the mean over the
#     seeds (filled mark), the two-way crossed bootstrap interval across seeds (thick bar) and the interval conditional on
#     the trained seeds (thin dark bar). Read from results_rev2/cpu/final/A_headline.csv and A_per_seed.csv.
#   - The four Supplementary figures are unchanged (copied from paper_srep_rev1/generated with the folder).
# Read-only on every result folder.
#
# Usage (from the project root): .venv\Scripts\python.exe -B paper_srep_rev2\gen\make_figures_rev2.py [--png <dir>]
import argparse

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import rev2_common as R
from rev2_common import FINAL, GEN, seedphrase, sval, ci
import make_figures_v3 as F                       # paper_v3/gen/make_figures_v3.py (output redirected)

mf = F.mf
mf.OUT = GEN
SLOTS, INK, INK2, REF_DARK, FULL = mf.SLOTS, mf.INK, mf.INK2, mf.REF_DARK, mf.FULL
P = pd.read_csv(FINAL / "A_per_seed.csv")
A = pd.read_csv(FINAL / "A_headline.csv")
ALL = sorted(P.seed.unique())
OLD = sorted(pd.read_csv(FINAL / "C_bsubset_rates.csv").seed.unique())
N_ALL, OLD_TXT = len(ALL), seedphrase(OLD)


def pipeline(png):
    fig, ax = plt.subplots(figsize=(FULL, 2.45))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.3)
    boxes = {
        "data": (0.0, 1.2, "Datasets\nLYCOS-IDS2017,\nLycoS-Unicas-\nIDS2018"),
        "model": (2.02, 1.2, f"Models\nFT-Transformer\n({N_ALL} seeds), XGBoost"),
        "clean": (4.04, 2.15, f"Clean explanations\nattention vs IG,\nGradientSHAP,\nocclusion, TreeSHAP\n({OLD_TXT})"),
        "attack": (4.04, 0.25, f"Constrained attacks\nA0, A1, A1b, A2, A3\n(projection + checker)\n({OLD_TXT})"),
        "faith": (6.06, 2.15, f"Agreement and\nfaithfulness\n(deletion, insertion)\n({OLD_TXT})"),
        "uatt": (6.06, 0.25, f"Faithfulness\nunder attack\n(mass ratio, margins)\n({OLD_TXT})"),
        "def": (8.08, 1.2, f"Detectors D, D$_+$ vs A6,\nA6x, A8, A8x ({N_ALL} seeds);\ncontrols vs own\n"
                           f"attackers ({OLD_TXT});\nequal-effort union"),
    }
    w, h = 1.9, 1.05
    for k, (x, y, t) in boxes.items():
        col = SLOTS[0] if k in ("clean", "faith") else SLOTS[1] if k in ("attack", "uatt") else SLOTS[2] \
            if k == "def" else REF_DARK
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=col,
                                    lw=1.2))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=5.6, color=INK)
    for a, b in [("data", "model"), ("model", "clean"), ("model", "attack"), ("clean", "faith"), ("attack", "uatt"),
                 ("faith", "def"), ("uatt", "def")]:
        xa, ya, _ = boxes[a]
        xb, yb, _ = boxes[b]
        ax.add_patch(FancyArrowPatch((xa + w, ya + h / 2), (xb, yb + h / 2), arrowstyle="-|>", mutation_scale=8,
                                     color=INK2, lw=0.9, shrinkA=2, shrinkB=2))
    mf.save(fig, "f_pipeline", png)


def headline(png):
    rows = [("secondary: stand-in, D+ faces A1+A8 x3", "A8 (stand-ins)", SLOTS[0], "o"),
            ("headline", "A8x (exact objective)", SLOTS[1], "D")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.2), sharey=True)
    for ax, yr, title in zip(axes, R.YEARS, ("LYCOS-IDS2017 (V1)", "LycoS-Unicas-IDS2018 (V1)")):
        for i, (u, name, col, mk) in enumerate(rows):
            r = A[(A.dataset.astype(str) == yr) & (A.rowset == "V1") & (A.row_rule == "primary") & (A.union == u)]
            assert len(r) == 1
            r = r.iloc[0]
            s = P[(P.dataset.astype(str) == yr) & (P.rowset == "V1") & (P.row_rule == "primary") & (P.union == u)]
            assert len(s) == N_ALL
            y = 1 - i
            ax.plot([r.crossed_boot_lo, r.crossed_boot_hi], [y, y], color=col, lw=2.2, solid_capstyle="butt", zorder=2,
                    alpha=0.55)
            ax.plot([r.cond_rows_lo, r.cond_rows_hi], [y, y], color=INK, lw=1.0, solid_capstyle="butt", zorder=3)
            ax.scatter([r.seed_mean], [y], s=44, marker=mk, color=col, edgecolor="white", linewidth=1.2, zorder=4)
            ax.scatter(s.delta, [y - 0.27] * len(s), s=18, marker=mk, facecolor="white", edgecolor=col, linewidth=0.9,
                       zorder=3, alpha=0.9)
            ax.text(r.seed_mean, y + 0.13,
                    f"{sval(r.seed_mean)} {ci(r.crossed_boot_lo, r.crossed_boot_hi)}; seeds above / below 0: "
                    f"{int(r.n_seeds_above_0)} / {int(r.n_seeds_below_0)}", ha="center", va="bottom", fontsize=5.6,
                    color=INK)
        ax.axvline(0, color=REF_DARK, lw=0.8, ls=":", zorder=1)
        ax.set_title(title)
        ax.set_yticks([1, 0])
        ax.set_yticklabels([r[1] for r in rows])
        ax.set_ylim(-0.6, 1.5)
        ax.set_xlabel(r"D$_+$ minus D, successful and undetected share")
        ax.grid(axis="y", visible=False)
    lo = min(a.get_xlim()[0] for a in axes)
    hi = max(a.get_xlim()[1] for a in axes)
    for a in axes:
        a.set_xlim(lo, hi)
    fig.text(0.99, 0.005, f"filled: mean over {N_ALL} seeds; light bar: across-seed 95% interval (crossed bootstrap); "
             f"dark bar: conditional on the {N_ALL} trained seeds; open: one mark per seed. Right of 0: D$_+$ leaves "
             "more rows undetected", ha="right", va="bottom", fontsize=5.2, color=INK2)
    fig.subplots_adjust(bottom=0.27)
    mf.save(fig, "f_headline", png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", default=None)
    args = ap.parse_args()
    mf.setup()
    pipeline(args.png)
    headline(args.png)

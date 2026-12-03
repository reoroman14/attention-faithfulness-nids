# Revision 2: print the headline table (D+ minus D under the equal-effort union, V1, primary row rule, 10 seeds) from
# the summary files results_rev2/cpu/final/A_headline.csv and A_per_seed.csv, and recompute from the per-seed values
# the parts that need no per-row file: the mean over seeds, the seed SD, the seed-level t interval (9 df) and the counts
# of seeds above, below and equal to zero. The crossed-bootstrap and conditional intervals are read from A_headline.csv;
# recomputing them needs the per-row attack files, which are not in this repository (src_rev2/cpu_final_rev2.py).
#
# Usage, from the repository root:  python src_rev2/print_headline_rev2.py
# Needs numpy, pandas and scipy only (versions in requirements.txt). Exit code 1 if a recomputed value differs.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FINAL = Path(__file__).resolve().parents[1] / "results_rev2" / "cpu" / "final"
ROWS = [("headline", "D+ (A1 + A8x x3) minus D (A1 + A6 x3)"),
        ("secondary: stand-in, D+ faces A1+A8 x3", "D+ (A1 + A8 x3) minus D (A1 + A6 x3), stand-in"),
        ("secondary: D faces A1+A6x x3", "D+ (A1 + A8x x3) minus D (A1 + A6x x3)")]


def sval(x):
    """Signed value as printed in the paper: 3 decimals, or 4 decimals when the value is not zero and |x| < 0.001."""
    if x != 0 and abs(x) < 0.001:
        return f"{x:+.4f}"
    return f"{x:+.3f}"


def main():
    head = pd.read_csv(FINAL / "A_headline.csv")
    per = pd.read_csv(FINAL / "A_per_seed.csv")
    bad = 0
    print("Revision 2 headline, V1, primary row rule, epsilon = 1 (source: results_rev2/cpu/final)")
    print(f"{'Dataset':8s} {'Comparison':48s} {'D':>6s} {'D+':>6s} {'Mean':>8s} {'Crossed 95%':>17s} "
          f"{'Seed t 95%':>17s} {'+/-/0':>7s} {'Conditional 95%':>17s}")
    for ds in (2017, 2018):
        for union, label in ROWS:
            h = head[(head.dataset == ds) & (head.rowset == "V1") & (head.row_rule == "primary") & (head.union == union)]
            p = per[(per.dataset == ds) & (per.rowset == "V1") & (per.row_rule == "primary") & (per.union == union)]
            assert len(h) == 1 and len(p) == 10, (ds, union, len(h), len(p))
            h = h.iloc[0]
            d = p.sort_values("seed")["delta"].to_numpy()
            # recompute from the per-seed values
            mean, sd = d.mean(), d.std(ddof=1)
            half = stats.t.ppf(0.975, len(d) - 1) * sd / np.sqrt(len(d))
            counts = (int((d > 0).sum()), int((d < 0).sum()), int((d == 0).sum()))
            checks = {
                "mean": (mean, h.seed_mean), "sd": (sd, h.seed_sd),
                "t_lo": (mean - half, h.seed_t_lo), "t_hi": (mean + half, h.seed_t_hi),
                "D": (p.undet_D.mean(), h.undet_D_seed_mean), "D+": (p.undet_Dplus.mean(), h.undet_Dplus_seed_mean),
            }
            for k, (a, b) in checks.items():
                if abs(a - b) > 1e-9:
                    print(f"  MISMATCH {ds} {union} {k}: recomputed {a} vs file {b}")
                    bad += 1
            if counts != (h.n_seeds_above_0, h.n_seeds_below_0, h.n_seeds_equal_0):
                print(f"  MISMATCH {ds} {union} seed counts: {counts}")
                bad += 1
            print(f"{ds:<8d} {label:48s} {h.undet_D_seed_mean:6.3f} {h.undet_Dplus_seed_mean:6.3f} "
                  f"{sval(mean):>8s} {'[' + sval(h.crossed_boot_lo) + ', ' + sval(h.crossed_boot_hi) + ']':>17s} "
                  f"{'[' + sval(mean - half) + ', ' + sval(mean + half) + ']':>17s} "
                  f"{'%d/%d/%d' % counts:>7s} {'[' + sval(h.cond_rows_lo) + ', ' + sval(h.cond_rows_hi) + ']':>17s}")
    print("Per-seed headline differences (seeds 0 to 9):")
    for ds in (2017, 2018):
        p = per[(per.dataset == ds) & (per.rowset == "V1") & (per.row_rule == "primary") & (per.union == "headline")]
        print(f"  {ds}: " + " / ".join(f"{x:+.3f}" for x in p.sort_values("seed")["delta"]))
    print(f"Recomputed values that differ from A_headline.csv: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

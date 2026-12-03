# Shared setup of the revision-2 generators (Task 59). Imports the Scientific Reports generators of paper_srep/gen
# (which import paper_v3/gen and paper/) unchanged and redirects their output to paper_srep_rev2/generated, so nothing
# in paper/, paper_v3/, paper_srep/ or paper_srep_rev1/ is written. Read-only on results/ and results_rev2/.
#
# Import this module before any other generator module.
import sys
from pathlib import Path

sys.dont_write_bytecode = True

REV2 = Path(__file__).resolve().parents[1]
ROOT = REV2.parent
sys.path.insert(0, str(ROOT / "paper_srep" / "gen"))

import srep_common as S                           # noqa: E402  (paper_srep/gen/srep_common.py)
import common                                     # noqa: E402  (paper_v3/gen/common.py)

S.SREP = REV2
S.GEN = REV2 / "generated"
common.GEN = S.GEN
GEN = S.GEN
FINAL = ROOT / "results_rev2" / "cpu" / "final"
CPU = ROOT / "results_rev2" / "cpu"
BSUB = ROOT / "results_rev2" / "stage9" / "adaptive_bsubset"
YEARS = ("2017", "2018")
YR = {"2017": "Seventeen", "2018": "Eighteen"}
fmt, fmts, bound, bounds = common.fmt, common.fmts, common.bound, common.bounds

# ---------------------------------------------------------------- Supplementary items of revision 2
# One new Supplementary Note (before the limitations note) and eight new Supplementary Tables (before the run records),
# so that the run-records table stays last. The numbering macros follow these lists.
S.SUPP_NOTES[:] = [("si_impl", "suppNoteImpl", "Implementation details"),
                   ("si_rand", "suppNoteRand", "Parameter randomisation check"),
                   ("si_neardup", "suppNoteNeardup", "Near-duplicate analysis"),
                   ("si_results", "suppNoteResults", "Supplementary results"),
                   ("si_rev", "suppNoteRev", "Training seeds, source rows, control b and FPR targets"),
                   ("si_limits", "suppNoteLimits", "Further limitations")]
NEW_SUPP_TABLES = [("t_r2_eligible", "suppTabRevEligible"), ("t_r2_per_seed", "suppTabRevPerSeed"),
                   ("t_r2_uncertainty", "suppTabRevUncertainty"), ("t_r2_extension", "suppTabRevExtension"),
                   ("t_r2_tpr", "suppTabRevTpr"), ("t_r2_second_draw", "suppTabRevDraw"),
                   ("t_r2_bsubset", "suppTabRevBsubset"), ("t_r2_fpr", "suppTabRevFpr")]
if ("t_r2_eligible", "suppTabRevEligible") not in S.SUPP_TABLES:
    i = S.SUPP_TABLES.index(("t_runs", "suppTabRuns"))
    S.SUPP_TABLES[i:i] = NEW_SUPP_TABLES
assert S.SUPP_TABLES[-1] == ("t_runs", "suppTabRuns")


def sval(v, d=3):
    # Signed point value; a non-zero value below 0.001 in absolute size is printed with one more decimal.
    return fmts(v, d + 1) if 0 < abs(v) < 10 ** -d else fmts(v, d)


def ci(lo, hi, d=3):
    return f"[{bounds(lo, d)}, {bounds(hi, d)}]"


def pct(v, d=0):
    return f"{100 * v:.{d}f}\\%"


def intc(v):
    return f"{int(round(v)):,}".replace(",", "{,}")


NUMWORD = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
           9: "nine", 10: "ten"}


def seedphrase(seeds):
    seeds = sorted(seeds)
    if len(seeds) == 1:
        return f"seed {seeds[0]}"
    if seeds == list(range(seeds[0], seeds[-1] + 1)) and len(seeds) > 2:
        return f"seeds {seeds[0]} to {seeds[-1]}"
    return "seeds " + ", ".join(str(s) for s in seeds[:-1]) + f" and {seeds[-1]}"


def rel(p):
    return Path(p).resolve().relative_to(ROOT).as_posix()

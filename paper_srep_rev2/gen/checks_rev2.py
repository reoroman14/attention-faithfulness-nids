# Checks of revision 2 (Task 59): every check of paper_srep/gen/checks_srep.py (run unchanged on the rev2 sources),
# with the wording list extended and the main-text caveats updated for revision 2, plus two static checks that stand in
# for a compile: every macro used in the flat files is defined (by \newcommand in the flat file, or used in the
# revision-1 submission, which the journal compiled) and every \label of a new Supplementary table is referenced.
#
# Usage: imported by build_srep_rev2.py; run as a script it checks the built folders.
import re
import sys
from pathlib import Path

import rev2_common as R
from rev2_common import S
import checks_srep as C

C.SEC = S.SREP / "sections"
# Wording that the revision-2 results do not support, and the A6 wording of reviewer point 5.
C.FORBIDDEN = C.FORBIDDEN + ["raised", "made evasion easier", "non-adaptive", "ignore", "ignoring"]
# Caveats that must stay in the main text (revision 2; the three-seed caveats of revision 1 are replaced).
C.CAVEATS = [
    ("effect not established across seeds", r"not established across (the \\nSeedsAll\{\} )?training seeds"),
    ("seed term share of the variance", r"seed\s+term carried \\rvSeedShareSeventeen"),
    ("conditional interval labelled", r"does not show that an effect holds across initialisations"),
    ("surrogate gradients for the rank scores", r"surrogate gradients[^.]*\\nRankScores"),
    ("a1 and a2 stand-in attackers", r"a1 and a2[^.]*stand-in"),
    ("control b: subset, three seeds, weak attacker", r"control b subset result is not established across seeds"),
    ("2018 floor", r"near a floor|close to the floor"),
    ("A6 versus A8x optimiser strength not measured", r"optimiser strength remains unmeasured|"
                                                    r"strong an attack on D as A8x is on D\$_\+\$ was not measured"),
    ("FPR targets not fully adaptive", r"not fully adaptive attacks\s+at\s+those\s+thresholds"),
    ("near-duplicate and class-mix limits", r"near-duplicate filter and the class mix"),
    ("results that stay at seeds 0 to 2 labelled", r"rest on \\rvSeedsOld"),
    ("no mechanism tested", r"did not test why")]
REV1_MAIN = Path("C:/attn_submission_srep_rev1/main.tex")
REV1_SI = Path("C:/attn_submission_srep_si_rev1/supplementary.tex")


def used_macros(t):
    t = C.strip_comments(t)
    t = re.sub(r"\\url\{[^}]*\}", " ", t)
    return set(re.findall(r"\\([A-Za-z]+)", t))


def defined_macros(t):
    d = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", t))
    for n in re.findall(r"\\newif\\if([A-Za-z]+)", t):
        d |= {"if" + n, n + "true", n + "false"}
    return d


def macro_check(name, flat, ref):
    known = used_macros(ref.read_text(encoding="ascii")) | defined_macros(flat)
    unknown = sorted(used_macros(flat) - known)
    print(f"[{name}] macros used: {len(used_macros(flat))}; defined in the file or used in the revision-1 submission: "
          f"{len(used_macros(flat)) - len(unknown)}; undefined: {unknown}")
    return [f"{name}: undefined macro \\{u}" for u in unknown]


def new_tables_referenced(si_flat):
    labels = [n for n, _ in R.NEW_SUPP_TABLES]
    body = si_flat[:si_flat.index(r"\section*{Supplementary Tables}")]
    miss = [n for n in labels if f"\\ref{{{n}}}" not in body]
    print(f"[si] new Supplementary tables referenced in the notes: {len(labels) - len(miss)} of {len(labels)}; "
          f"missing {miss}")
    return [f"si: table {m} not referenced" for m in miss]


def check(main_flat, si_flat):
    bad = C.check(main_flat, si_flat)
    bad += macro_check("main", main_flat, REV1_MAIN)
    bad += macro_check("si", si_flat, REV1_SI)
    bad += new_tables_referenced(si_flat)
    print(f"[result, revision 2] violations: {len(bad)}")
    for b in bad:
        print(f"         {b}")
    return bad


if __name__ == "__main__":
    m = (Path("C:/attn_submission_srep_rev2") / "main.tex").read_text(encoding="ascii")
    s = (Path("C:/attn_submission_srep_si_rev2") / "supplementary.tex").read_text(encoding="ascii")
    sys.exit(1 if check(m, s) else 0)

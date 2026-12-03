# Build of revision 2 of the Scientific Reports version (Task 59). Imports the build of paper_srep/gen unchanged and
# redirects it to the sources in paper_srep_rev2 and to two new flat output folders:
#   C:\attn_submission_srep_rev2     main.tex, references.bib, f_pipeline.pdf, f_headline.pdf
#   C:\attn_submission_srep_si_rev2  supplementary.tex, references.bib and the 4 Supplementary figure PDFs
# All checks of checks_rev2.check() (every check of checks_srep plus the revision-2 checks) run before anything is
# written; the build stops on any violation. The folders of the first submission, of revision 1 and the release copies
# are protected; files that would be overwritten are first copied to scratch\srep_backups\<time>.
#
# Usage (from the project root): .venv\Scripts\python.exe -B paper_srep_rev2\gen\build_srep_rev2.py [--dry]
import sys

import rev2_common as R
from rev2_common import S
import make_bib_srep as B                         # noqa: F401
import checks_rev2
import build_srep

build_srep.MAIN_DIR = R.Path("C:/attn_submission_srep_rev2")
build_srep.SI_DIR = R.Path("C:/attn_submission_srep_si_rev2")
build_srep.PROTECTED += [R.Path(p) for p in ("C:/attn_submission_srep", "C:/attn_submission_srep_si",
                                             "C:/attn_release_srep", "C:/attn_submission_srep_rev1",
                                             "C:/attn_submission_srep_si_rev1")]


def main(dry):
    bib = (S.SREP / "references.bib").read_bytes()
    main_flat = build_srep.flatten((S.SREP / "main.tex").read_text(encoding="utf-8"))
    si_flat = build_srep.flatten(build_srep.si_source())
    bad = checks_rev2.check(main_flat, si_flat)
    assert not bad, f"build stopped, {len(bad)} check violations: {bad}"
    if dry:
        out = R.REV2 / "gen" / "dry"
        out.mkdir(exist_ok=True)
        (out / "main.tex").write_bytes(main_flat.encode("ascii"))
        (out / "supplementary.tex").write_bytes(si_flat.encode("ascii"))
        print(f"dry run: flat files in {out}")
        return
    files = {"main.tex": main_flat.encode("ascii"), "references.bib": bib}
    for n, _ in S.MAIN_FIGURES:
        files[f"{n}.pdf"] = (S.GEN / f"{n}.pdf").read_bytes()
    build_srep.write(build_srep.MAIN_DIR, files)
    files = {"supplementary.tex": si_flat.encode("ascii"), "references.bib": bib}
    for n, _ in S.SUPP_FIGURES:
        files[f"{n}.pdf"] = (S.GEN / f"{n}.pdf").read_bytes()
    build_srep.write(build_srep.SI_DIR, files)


if __name__ == "__main__":
    main("--dry" in sys.argv)

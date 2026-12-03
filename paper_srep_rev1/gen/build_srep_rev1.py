# Build of revision 1 of the Scientific Reports version (Task 51). Imports the existing generators and build of
# paper_srep/gen unchanged and redirects them to the sources in paper_srep_rev1 and to two new output folders:
#   C:\attn_submission_srep_rev1     main.tex, references.bib, f_pipeline.pdf, f_headline.pdf
#   C:\attn_submission_srep_si_rev1  supplementary.tex, references.bib and the 4 Supplementary figure PDFs
#                                    (written only if supplementary.tex or references.bib differs from the first
#                                    submission in C:\attn_submission_srep_si)
# All checks of checks_srep.check() run before anything is written; the build stops on any violation. The folders of
# the first submission and the release working copy are protected.
#
# Usage (from the project root): .venv\Scripts\python.exe -B paper_srep_rev1\gen\build_srep_rev1.py [--dry]
import sys

sys.dont_write_bytecode = True
from pathlib import Path

REV1 = Path(__file__).resolve().parents[1]
OLD_GEN = REV1.parent / "paper_srep" / "gen"
sys.path.insert(0, str(OLD_GEN))

import srep_common as S                           # noqa: E402
S.SREP = REV1
S.GEN = REV1 / "generated"
import make_bib_srep as B                         # noqa: E402,F401
import checks_srep                                # noqa: E402
import build_srep                                 # noqa: E402

checks_srep.SEC = REV1 / "sections"
build_srep.MAIN_DIR = Path("C:/attn_submission_srep_rev1")
build_srep.SI_DIR = Path("C:/attn_submission_srep_si_rev1")
build_srep.PROTECTED += [Path(p) for p in ("C:/attn_submission_srep", "C:/attn_submission_srep_si",
                                           "C:/attn_release_srep")]
OLD_SI = Path("C:/attn_submission_srep_si")


def main(dry):
    bib = (S.SREP / "references.bib").read_bytes()
    main_flat = build_srep.flatten((S.SREP / "main.tex").read_text(encoding="utf-8"))
    si_flat = build_srep.flatten(build_srep.si_source())
    bad = checks_srep.check(main_flat, si_flat)
    assert not bad, f"build stopped, {len(bad)} check violations: {bad}"
    si_same = (si_flat.encode("ascii") == (OLD_SI / "supplementary.tex").read_bytes())
    bib_same = (bib == (OLD_SI / "references.bib").read_bytes())
    print(f"[si] supplementary.tex identical to the first submission: {si_same}; references.bib identical: {bib_same}")
    if dry:
        out = REV1 / "gen" / "dry"
        out.mkdir(exist_ok=True)
        (out / "main.tex").write_bytes(main_flat.encode("ascii"))
        (out / "supplementary.tex").write_bytes(si_flat.encode("ascii"))
        print(f"dry run: flat files in {out}")
        return
    files = {"main.tex": main_flat.encode("ascii"), "references.bib": bib}
    for n, _ in S.MAIN_FIGURES:
        files[f"{n}.pdf"] = (S.GEN / f"{n}.pdf").read_bytes()
    build_srep.write(build_srep.MAIN_DIR, files)
    if si_same:
        print("SI unchanged: C:\\attn_submission_srep_si_rev1 not created")
        return
    # Task 52: leave an existing rev1 SI folder alone when the SI would be byte-identical to it.
    cur = build_srep.SI_DIR
    if (cur / "supplementary.tex").exists():
        want = {"supplementary.tex": si_flat.encode("ascii"), "references.bib": bib}
        want.update({f"{n}.pdf": (S.GEN / f"{n}.pdf").read_bytes() for n, _ in S.SUPP_FIGURES})
        have = {p.name: p.read_bytes() for p in cur.iterdir() if p.is_file()}
        if have == want:
            print(f"[si] {cur} already holds identical files: not rewritten")
            return
    files = {"supplementary.tex": si_flat.encode("ascii"), "references.bib": bib}
    for n, _ in S.SUPP_FIGURES:
        files[f"{n}.pdf"] = (S.GEN / f"{n}.pdf").read_bytes()
    build_srep.write(build_srep.SI_DIR, files)


if __name__ == "__main__":
    main("--dry" in sys.argv)

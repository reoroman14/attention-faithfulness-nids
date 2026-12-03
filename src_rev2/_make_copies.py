# Task 55: creates the src_rev2 copies of the src modules needed for the revision-2 runs (mechanical part only).
# Run once from the project root:  .venv\Scripts\python.exe -B src_rev2\_make_copies.py
# It refuses to overwrite an existing copy. The manual edits that follow are listed in
# results_rev2\CHANGES_src_rev2.md together with the full diff of every copy against src\.
#
# Mechanical replacements (every copied module):
#   M1  "from src." -> "from src_rev2."; "from src import" -> "from src_rev2 import"
#   M2  'ROOT / "results"' -> 'RESULTS' (the RevPath overlay root, src_rev2/rev2paths.py)
#   M3  'ROOT / "PROGRESS.md"' -> 'RESULTS / "PROGRESS_rev2.md"' (the project PROGRESS.md is never written)
#   M4  a header line naming the original, and "from src_rev2.rev2paths import RESULTS" after the first import block
#   M5  default seed lists emptied: '"seeds": [0, 1, 2]' -> '"seeds": []', '"seeds_e": [0, 2]' -> '"seeds_e": []',
#       'SEEDS = [0, 1, 2]' -> 'SEEDS = []' (seeds must now be given explicitly)
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, DST = ROOT / "src", ROOT / "src_rev2"
MODULES = ["config", "metrics", "models/__init__", "models/ft_transformer", "preprocess", "utils", "stage2_train",
           "stage3_explain", "stage4_attack", "stage4_constraints", "stage4b_followup", "stage5_fullrun",
           "stage6_defense", "stage6b_defense", "stage6c_defense", "stage6d_final", "stage6e_strong",
           "stage7b_prepare_train_2018", "stage7d_attack_2018", "stage7e_defense_2018", "stage9_dplus_ablation",
           "stage9b_dplus_adaptive", "stage9c_a8x", "stage9d_a6x"]
REPL = [
    (re.compile(r"\bfrom src\."), "from src_rev2."),
    (re.compile(r"\bfrom src import\b"), "from src_rev2 import"),
    (re.compile(r'ROOT / "results"'), "RESULTS"),
    (re.compile(r'ROOT / "PROGRESS\.md"'), 'RESULTS / "PROGRESS_rev2.md"'),
    (re.compile(r'"seeds": \[0, 1, 2\]'), '"seeds": []'),
    (re.compile(r'"seeds_e": \[0, 2\]'), '"seeds_e": []'),
    (re.compile(r"^SEEDS = \[0, 1, 2\]$", re.M), "SEEDS = []"),
]


def main():
    for m in MODULES:
        dst = DST / f"{m}.py"
        if dst.exists():
            sys.exit(f"refusing to overwrite {dst}")
    for m in MODULES:
        src, dst = SRC / f"{m}.py", DST / f"{m}.py"
        dst.parent.mkdir(parents=True, exist_ok=True)
        t = src.read_text(encoding="utf-8")
        for pat, rep in REPL:
            t = pat.sub(rep, t)
        lines = t.split("\n")
        # M4: insert the overlay import after the last top-level import line of the first import block
        last = None
        for i, ln in enumerate(lines):
            if ln.startswith(("import ", "from ")):
                last = i
            elif last is not None and ln.strip() and not ln.startswith((" ", ")", "#")):
                break
        ins = "from src_rev2.rev2paths import RESULTS  # rev2 (M4): path overlay and write guard"
        if m != "models/__init__" and last is not None:
            # a parenthesised import may continue on the next lines: move past its closing parenthesis
            j = last
            if "(" in lines[j] and ")" not in lines[j]:
                while ")" not in lines[j]:
                    j += 1
            lines.insert(j + 1, ins)
        hdr = f"# src_rev2 copy (Task 55) of src/{m}.py; every change is listed in results_rev2/CHANGES_src_rev2.md."
        dst.write_text(hdr + "\n" + "\n".join(lines), encoding="utf-8")
        print(f"copied {m}")
    shutil.copystat  # (file times are not copied)


if __name__ == "__main__":
    main()

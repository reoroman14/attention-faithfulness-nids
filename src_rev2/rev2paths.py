# src_rev2 (Task 55): path overlay and write guard for the revision-2 runs.
#
# Every result path in src_rev2 is a RevPath under RESULTS (= C:\attn_faithfulness_nids\results_rev2).
#   Writing: always to results_rev2 (open/io.open in a write mode, DataFrame.to_parquet/to_csv/to_pickle, np.save*,
#            torch.save, xgboost save_model, Path.write_text/write_bytes/mkdir/touch/unlink/rename/replace).
#   Reading: results_rev2 if the file exists there; otherwise the file under results\ IF it is allowed as an input
#            (fallback_allowed): files of the existing seeds 0, 1, 2 (a path part "seed0", "ftt_seed1.pt", ...), or a
#            seed-independent input on the whitelist below (data, preprocessing, selection, near-duplicate flags,
#            saved run configs). Year-level aggregates of the old runs (summaries, gate files, logs, markers) are never
#            read through the overlay, so their existence cannot make a new run skip work.
#   Guard:   any write whose target is outside results_rev2 and outside the system temp folder raises
#            PermissionError. In particular nothing can be written under C:\attn_faithfulness_nids\results\.
# The root can be moved to a sub-folder of results_rev2 for self-tests with the environment variable
# ATTN_REV2_RESULTS (it must stay inside results_rev2).
import builtins
import io
import os
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD_RESULTS = ROOT / "results"
REV2_BASE = ROOT / "results_rev2"
NEW_RESULTS = Path(os.environ.get("ATTN_REV2_RESULTS", str(REV2_BASE))).resolve()
if not (NEW_RESULTS == REV2_BASE or REV2_BASE in NEW_RESULTS.parents):
    raise RuntimeError(f"ATTN_REV2_RESULTS must be inside {REV2_BASE}, got {NEW_RESULTS}")
OLD_SEEDS = (0, 1, 2)
ALLOWED_WRITE_ROOTS = [REV2_BASE.resolve(), Path(tempfile.gettempdir()).resolve()]

# Seed-independent inputs that may be read from results\ (prefixes of the path relative to results\).
FALLBACK_PREFIXES = (
    "stage1/", "stage2/preprocess.json", "stage2/class_weights.json", "stage2/xgb.json",
    "stage2/xgb_all_rounds.json", "stage3/", "stage3c/", "stage4/", "stage4_constraints.csv",
    "stage7/data/", "stage7/preprocess.json", "stage7/xgb.json", "stage7/stage7c/raw/",
    "stage7/stage7d/stage7d_source_positions.npy", "stage7/stage7d/stage7d_constraints_2018_floors.csv",
    "stage8/neardup_rows_2017.parquet", "stage8/neardup_rows_2018.parquet",
    "runs/20261005-170553_stage6d_final/config.json", "runs/20261006-144518_stage7e_defense_2018/config.json",
)
_SEED_RE = re.compile(r"(?:^|[/_])seed([0-9]+)(?=$|[/_.])")


def fallback_allowed(rel):
    seeds = [int(x) for x in _SEED_RE.findall(rel)]
    if seeds:
        return all(s in OLD_SEEDS for s in seeds)
    return any(rel == p or rel.startswith(p) for p in FALLBACK_PREFIXES)


def _under(p, root):
    try:
        Path(p).relative_to(root)
        return True
    except ValueError:
        return False


class RevPath(type(Path())):
    # Logical path under NEW_RESULTS; os.fspath() gives the path to read (see module header).
    def _rel(self):
        # Path relative to NEW_RESULTS (posix), or None when the path is not under it (then no overlay at all).
        try:
            return Path(super().__str__()).relative_to(NEW_RESULTS).as_posix()
        except ValueError:
            return None

    @property
    def new(self):
        return Path(super().__str__())

    @property
    def old(self):
        r = self._rel()
        if r is None:
            return self.new
        return OLD_RESULTS if r == "." else OLD_RESULTS / r

    def read_target(self):
        n = self.new
        if os.path.exists(n):
            return n
        r = self._rel()
        if r not in (None, ".") and fallback_allowed(r) and os.path.exists(self.old):
            return self.old
        return n

    def __fspath__(self):
        return str(self.read_target())

    # ---- writing always goes to the new location
    def mkdir(self, mode=0o777, parents=False, exist_ok=False):
        check_write(self.new)
        return self.new.mkdir(mode=mode, parents=parents, exist_ok=exist_ok)

    def touch(self, mode=0o666, exist_ok=True):
        check_write(self.new)
        return self.new.touch(mode=mode, exist_ok=exist_ok)

    def unlink(self, missing_ok=False):
        check_write(self.new)
        return self.new.unlink(missing_ok=missing_ok)

    def rename(self, target):
        check_write(self.new), check_write(_write_target(target))
        return self.new.rename(_write_target(target))

    def replace(self, target):
        check_write(self.new), check_write(_write_target(target))
        return self.new.replace(_write_target(target))

    def rmdir(self):
        check_write(self.new)
        return self.new.rmdir()

    def resolve(self, strict=False):
        return self

    def absolute(self):
        return self

    # ---- listing: union of the new folder and the allowed files of the old folder
    def _union(self, it_new, it_old):
        out, seen = [], set()
        for p in it_new:
            q = RevPath(p)
            out.append(q), seen.add(q._rel())
        if self._rel() is None:
            it_old = []
        for p in it_old:
            rel = Path(p).relative_to(OLD_RESULTS).as_posix()
            if rel not in seen and fallback_allowed(rel):
                out.append(RevPath(NEW_RESULTS / rel)), seen.add(rel)
        return out

    def glob(self, pattern, **kw):
        n, o = self.new, self.old
        return iter(self._union(n.glob(pattern, **kw) if n.is_dir() else [], o.glob(pattern, **kw) if o.is_dir() else []))

    def rglob(self, pattern, **kw):
        n, o = self.new, self.old
        return iter(self._union(n.rglob(pattern, **kw) if n.is_dir() else [],
                                o.rglob(pattern, **kw) if o.is_dir() else []))

    def iterdir(self):
        n, o = self.new, self.old
        return iter(self._union(n.iterdir() if n.is_dir() else [], o.iterdir() if o.is_dir() else []))


RESULTS = RevPath(NEW_RESULTS)


def set_seeds(target, seeds, mode):
    # Fills the list `target` in place (modules import it by reference) with the seeds of this run.
    #   mode "new": only new seeds (not 0, 1, 2), for every phase that writes per-seed files into the standard folders,
    #               so no file of seeds 0 to 2 can be shadowed by a revision-2 file of the same name;
    #   mode "old": only seeds 0, 1, 2 (second draw and control b subset, which write into their own folders);
    #   mode "any": CPU summaries. seeds None leaves `target` unchanged.
    if seeds is None:
        return target
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise SystemExit("src_rev2: --seeds is required (see results_rev2/DECISIONS_rev2.md)")
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"src_rev2: repeated seeds {seeds}")
    if mode == "new" and any(s in OLD_SEEDS for s in seeds):
        raise SystemExit(f"src_rev2: this phase takes new seeds only (not {OLD_SEEDS}); got {seeds}")
    if mode == "old" and any(s not in OLD_SEEDS for s in seeds):
        raise SystemExit(f"src_rev2: this phase takes seeds {OLD_SEEDS} only; got {seeds}")
    target[:] = seeds
    return target


def _write_target(p):
    if isinstance(p, RevPath):
        return p.new
    if isinstance(p, (str, bytes, os.PathLike)):
        return Path(os.fsdecode(os.fspath(p)))
    return None                                     # file objects, buffers: no path to check


def check_write(p):
    if p is None:
        return
    a = Path(os.path.abspath(p))
    if any(_under(a, r) for r in ALLOWED_WRITE_ROOTS):
        return
    raise PermissionError(f"src_rev2 write guard: refusing to write {a} (only {REV2_BASE} and the temp folder)")


def _is_write_mode(mode):
    return any(ch in mode for ch in "wax+")


def _wrap_open(orig):
    def opener(file, mode="r", *a, **k):
        if isinstance(file, int):
            return orig(file, mode, *a, **k)
        if _is_write_mode(mode):
            t = _write_target(file)
            check_write(t)
            if isinstance(file, RevPath):
                file = t
        return orig(file, mode, *a, **k)
    opener.__rev2_guard__ = True
    return opener


def _wrap_path_writer(orig, path_arg=0):
    def f(*a, **k):
        a = list(a)
        if len(a) > path_arg:
            t = _write_target(a[path_arg])
            check_write(t)
            if isinstance(a[path_arg], RevPath):
                a[path_arg] = t
        return orig(*a, **k)
    f.__rev2_guard__ = True
    return f


def _wrap_os_fn(orig, n_paths=1):
    def f(*a, **k):
        for x in a[:n_paths]:
            check_write(_write_target(x))
        a = tuple(_write_target(x) if isinstance(x, RevPath) else x for x in a[:n_paths]) + tuple(a[n_paths:])
        return orig(*a, **k)
    f.__rev2_guard__ = True
    return f


def install_guard():
    if getattr(builtins.open, "__rev2_guard__", False):
        return
    builtins.open = _wrap_open(builtins.open)
    io.open = builtins.open
    for name, n in (("makedirs", 1), ("mkdir", 1), ("remove", 1), ("unlink", 1), ("rmdir", 1), ("rename", 2),
                    ("replace", 2)):
        setattr(os, name, _wrap_os_fn(getattr(os, name), n))
    import numpy as np
    for name in ("save", "savez", "savez_compressed"):
        setattr(np, name, _wrap_path_writer(getattr(np, name), 0))
    import pandas as pd
    for name in ("to_parquet", "to_csv", "to_pickle"):
        setattr(pd.DataFrame, name, _wrap_path_writer(getattr(pd.DataFrame, name), 1))
    setattr(pd.Series, "to_csv", _wrap_path_writer(pd.Series.to_csv, 1))
    try:
        import torch
        torch.save = _wrap_path_writer(torch.save, 1)
    except ImportError:
        pass
    try:
        import xgboost
        xgboost.Booster.save_model = _wrap_path_writer(xgboost.Booster.save_model, 1)
    except ImportError:
        pass


install_guard()

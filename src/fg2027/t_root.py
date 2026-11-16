#!/usr/bin/env python3
"""
t_root.py — run an unmodified fg2027 script against the MATCHED cache, with every output re-rooted under results/fg2027/T/root/.
fglib.FG and fglib.CACHE are re-pointed BEFORE any other project module is imported, so every FG-derived path (C/, raw/, N/, O/,
L/, models/, logs/, progress.log of that script) resolves inside T/root/ — the original artifacts cannot be written.
Inputs the scripts read from FG are copied (never symlinked) into T/root/ by `t_root.py --setup`:
  L/l1_items.csv (official split items, used by l2 / n_l2 / o2 / o3); the matched cache (T/root/cache/celeb|ff.npz + meta) and the
  matched Xception store (T/root/L/xception_celeb.npz) are written there by t1_cache.py.
Usage: t_root.py --setup | t_root.py <script.py> [args …]
"""

import runpy
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fglib as L

ORIG_FG = L.FG
TROOT = ORIG_FG / "T" / "root"


def setup():
    for d in ("cache", "L", "C", "raw", "O", "N", "models", "logs"): (TROOT / d).mkdir(parents=True, exist_ok=True)
    for rel in ("L/l1_items.csv",):
        dst = TROOT / rel
        if not dst.exists(): shutil.copy2(ORIG_FG / rel, dst)
    print("T/root ready:", TROOT)


def _epoch_skip_singleton(model, loader, crit, opt):
    """fglib._epoch, except a batch of size 1 is skipped (BatchNorm cannot train on one sample; U2). Identical to the original
    for every run whose training set size is not 1 mod 64 — the shuffle order and all other batches are unchanged."""
    model.train()
    for wb, db, cb, lb in loader:
        if len(lb) == 1: continue
        wb, db, cb, lb = wb.to(L.DEVICE), db.to(L.DEVICE), cb.to(L.DEVICE), lb.to(L.DEVICE)
        opt.zero_grad(); crit(model(wb, db, cb), lb).backward(); opt.step()


def main():
    if sys.argv[1] == "--setup": return setup()
    L.FG = TROOT; L.CACHE = TROOT / "cache"
    L._epoch = _epoch_skip_singleton                           # U2: batch-of-one fix (train_fixed / train_early_stop look it up at call time)
    script = str(HERE / sys.argv[1]); sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()

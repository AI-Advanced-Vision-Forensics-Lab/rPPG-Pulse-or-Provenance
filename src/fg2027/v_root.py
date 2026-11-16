#!/usr/bin/env python3
"""
v_root.py — run an UNMODIFIED fg2027 script on the matched feature cache (read-only: results/fg2027/T/root/cache, the cache every
matched E1/E2 number uses) with every output re-rooted under results/fg2027/V/root/. Same mechanism as t_root.py (fglib.FG / CACHE
re-pointed before any other project import) including its batch-of-one guard (a training batch of size 1 is skipped).
Usage: v_root.py <script.py> [args …]
"""
import runpy
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fglib as L
import t_root

VROOT = L.FG / "V" / "root"


def main():
    for d in ("raw", "C", "logs", "models"): (VROOT / d).mkdir(parents=True, exist_ok=True)
    L.CACHE = L.FG / "T" / "root" / "cache"; L.FG = VROOT
    L._epoch = t_root._epoch_skip_singleton
    script = str(HERE / sys.argv[1]); sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()

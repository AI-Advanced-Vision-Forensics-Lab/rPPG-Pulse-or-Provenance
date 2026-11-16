#!/usr/bin/env python3
"""
run_stage.py - run one stage of the pipeline the way the original drivers did: a dry run first (one seed, small subsets,
outputs marked _dry), then the real run. Stage code lives in src/fg2027/{rev,s,t,u}_stages.py and is not changed here.

  R1-R3, R5-R10  rev_stages.py   matched-sampling traces, POS, imbalance metrics, cluster CIs, window length, failures,
                                 pulse injection (FF++), standard detectors (unmatched), DeepFakesON-Phys
  S1-S5          s_stages.py     FF++ window diagnostic, cross-source scoring, real vs real, transfer, FF++ injection
  T1-T6          t_stages.py     matched feature cache, causal tests, normalization ladder, CLIP vs fusion, protocols, TPSMM
  U1, U2, U4-U10 u_stages.py     band-removal control, T5 rerun, FF++ cache, TPSMM checkpoint, notches/CRF, spectra,
                                 pulse injection (TF), matched standard detectors, paired O1 CIs

Usage: python scripts/run_stage.py STAGE [--dry-only | --real-only]
Each job writes its log under <results_root>/logs/jobs; progress.log, failures.log and decisions.md go to <results_root>.
"""

import argparse
import importlib
import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC / "fg2027")); sys.path.insert(0, str(SRC))
os.chdir(SRC / "fg2027")
sys.dont_write_bytecode = True

MODULES = {"R": "rev_stages", "S": "s_stages", "T": "t_stages", "U": "u_stages"}
NOT_RELEASED = {"R4": "r4.py (test-only audit, not used in the paper)", "R11": "r11.py (internal cross-file number check)",
                "U3": "r11.py (internal cross-file number check)"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", help="stage name, e.g. R1, S3, T5, U9")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-only", action="store_true", help="only the dry run")
    g.add_argument("--real-only", action="store_true", help="skip the dry run")
    a = ap.parse_args()
    st = a.stage.upper()
    if st in NOT_RELEASED: sys.exit(f"{st} needs {NOT_RELEASED[st]}, which is not part of this release")
    if st[:1] not in MODULES: sys.exit(f"unknown stage {st}")
    fn = getattr(importlib.import_module(MODULES[st[0]]), f"stage_{st}", None)
    if fn is None: sys.exit(f"no stage_{st} in {MODULES[st[0]]}.py")
    for dry in ((True,) if a.dry_only else (False,) if a.real_only else (True, False)):
        print(f"== {st} {'dry run' if dry else 'real run'}", flush=True)
        fn(dry=dry)
    print(f"== {st} done")


if __name__ == "__main__":
    main()

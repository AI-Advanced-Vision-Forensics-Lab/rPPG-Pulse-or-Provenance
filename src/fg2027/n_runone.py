#!/usr/bin/env python3
"""
n_runone.py — run_one.py unchanged, plus (1) per-video test predictions saved next to the run (<base>.preds.csv) and
(2) optional fixed-epoch training (spec "fixed_epochs": true → fglib.train_fixed, 30 epochs, no validation/early stopping,
the LOMO procedure). Used by N1 (re-creating E2 / S0 / E1 cells with predictions, to bootstrap them) and N3.
run_one.py itself is not modified; its functions are wrapped. Outputs: raw/<experiment>/<protocol>/<model>/s<seed>.*
spec extra keys: "fixed_epochs" (bool), "source_experiment" (the stored experiment this run re-creates, for the check).
"""

import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

import fglib as L
import run_one as R

SPEC = json.loads(sys.argv[sys.argv.index("--spec") + 1])
PREDS = {}


def evaluate_with_preds(model, test_sets):
    aucs, counts = R.__dict__["_orig_evaluate"](model, test_sets)
    for m, a in test_sets.items():
        p = torch.sigmoid(L.predict(model, a)).cpu().numpy()
        df = pd.DataFrame(dict(key=a["S"], label=a["L"].astype(int), prob=p)).groupby(["key", "label"], as_index=False).prob.mean()
        df["method"] = np.where(df.label == 1, m, "real")
        for r in df.itertuples():
            PREDS[(r.key, r.label)] = (r.method, r.prob)
    return aucs, counts


if SPEC.get("fixed_epochs"):
    _tf = L.train_fixed
    def _fixed(model, tr, va, seed, n_epochs=30, lr=1e-3, patience=5, val_score=None):
        model, info = _tf(model, tr, seed, n_epochs=n_epochs, lr=lr)
        info = dict(info or {}); info.setdefault("selection", f"fixed {n_epochs} epochs, no validation (N3: matches LOMO cells)")
        return model, info
    L.train_early_stop = _fixed

R._orig_evaluate = R.evaluate
R.evaluate = evaluate_with_preds
_orig_write = L.write_csv_atomic


def write(path, df):
    path = str(path)
    if path.endswith(".counts.csv") and PREDS:     # preds written before the .csv that marks the run done
        rows = [dict(key=k, method=m, label=lab, prob=p) for (k, lab), (m, p) in PREDS.items()]
        _orig_write(path.replace(".counts.csv", ".preds.csv"), pd.DataFrame(rows).sort_values(["label", "method", "key"]))
    return _orig_write(path, df)


L.write_csv_atomic = write
sys.argv = [a for a in sys.argv]
R.main()

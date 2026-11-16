#!/usr/bin/env python3
"""
v_runs.py — V: table fill-ins under MATCHED sampling (one window per video, frames 0–159; videos < 160 frames excluded). All outputs
under results/fg2027/V/. Same pipeline as R1 (r_lib rows, per-window z-score, PulseGuard 1D ResNet via night_lib.train_resnet,
fixed 30 epochs, 5 seeds; splits: TF = C2 identity split, F2 = strict split, FF++ = official split) and the same bootstrap as the
R/T numbers (r_eval.video_boot: 1,000 resamples of videos within method × class, reals shared; seed-mean of the mean-over-methods AUC).
  train  --spec {set, signal, cond, seed[, need_rf]} → V/raw/<protocol>/resnet1d_<signal>_<cond>/s<seed>.preds.csv (+ .json)
  boot   all V/raw runs → V/v_runs_bootstrap.csv (AUC mean ± seed sd, video CI, n per class)
  p3bg   Table II (b): background-patch CHROM band variants with the reimplementation's own code (t3_p3 = p3_standalone evaluate,
         window 0, videos >= 160 frames; StandardScaler + logistic regression, deterministic — no seeds; its own bootstrap)
         → V/v2b_p3_background_bands.csv
"""

import argparse
import json
import os
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import fglib as L

VD = L.FG / "V"
PROTO = {"fps25": "tf_fps25", "f_native:FS": "fs_native", "f_native:FR": "fr_native", "g_native": "ff_native", "res_norm": "tf_res_norm"}


def cmd_train(a):
    import torch
    import night_lib as N
    import r_lib as R
    spec = json.loads(a.spec); torch.set_num_threads(2); L.set_determinism()
    s = spec["set"].split(":")[0]
    vs = R.video_set(s, 160, need_rf=spec.get("need_rf", True))
    r = R.rows(spec["set"], spec["signal"], spec["cond"], 160, vs=vs)
    keys = np.array([x[0] for x in r]); kinds = np.array([x[1] for x in r]); meth = np.array([x[2] for x in r]); sp = np.array([x[3] for x in r])
    X = np.stack([x[4] for x in r]).astype(np.float32); y = (kinds == "fake").astype(np.float32); tr, te = sp == "train", sp == "test"
    m = N.train_resnet(X[tr], y[tr], spec["seed"], epochs=1 if a.dry else 30)
    v = N.video_table(keys[te], kinds[te], meth[te], N.predict_resnet(m, X[te]))
    od = VD / ("raw_dry" if a.dry else "raw") / PROTO[spec["set"]] / f"resnet1d_{spec['signal']}_{spec['cond']}"; od.mkdir(parents=True, exist_ok=True)
    L.write_csv_atomic(od / f"s{spec['seed']}.preds.csv", v[["key", "method", "label", "prob"]])
    (od / f"s{spec['seed']}.json").write_text(json.dumps(dict(spec=spec, n_train=int(tr.sum()), n_test_real=int((v.label == 0).sum()),
        n_test_fake=int((v.label == 1).sum()), sampling="one window per video (frames 0-159), >=160 native frames", epochs=30, model="PulseGuard 1D ResNet",
        scripts_md5=L.script_hashes()), indent=1, default=str))
    print("OK", spec, int((v.label == 0).sum()), int((v.label == 1).sum()))


def cmd_boot(a):
    import r_eval as E
    base = VD / ("raw_dry" if a.dry else "raw"); out = []
    for d in sorted(base.glob("*/*")):
        g = E.load_dir(d)
        if not g: continue
        mt = E.metrics(g)[0]; ci = E.video_boot(g, B=100 if a.dry else 1000)
        out.append(dict(protocol=d.parent.name, model=d.name, auc_mean=mt["auc_mean"], auc_sd=mt["auc_sd"], ci_lo=ci["video_ci_lo"], ci_hi=ci["video_ci_hi"],
                        n_methods=mt["n_methods"], n_seeds=mt["n_seeds"], n_test_real=mt["n_real"], n_test_fake=mt["n_fake_total"]))
    D = pd.DataFrame(out); L.write_csv_atomic(VD / f"v_runs_bootstrap{'_dry' if a.dry else ''}.csv", D); print(D.round(4).to_string(index=False))


def cmd_p3bg(a):
    import t3_p3 as P3
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    ext = str(L.FG / "P" / "p3_extract"); rows = []
    for fn in sorted(os.listdir(ext)):
        if not fn.endswith(".npz") or ".tmp" in fn: continue
        z = np.load(os.path.join(ext, fn))
        if len(z["windows"]) == 0 or int(z["n"]) < P3.WIN: continue                          # matched: >= 160 frames
        fs = float(z["fps"])
        for i in range(len(z["windows"])):
            if int(z["windows"][i]) != 0: continue                                             # matched: window 0 only
            if np.isnan(z["bg"][i]).any(): continue
            rows.append(dict(key=str(z["key"]), kind=str(z["kind"]), method=str(z["method"]), split=P3.split_of(str(z["identity"])), bg=P3.spectrum(z["bg"][i], fs)))
    d = pd.DataFrame(rows); G = P3.GRID; out = []
    for name, mask in (("background patch CHROM, full spectrum", None), ("background patch CHROM, 0.7-4 Hz only", (G >= 0.7) & (G < 4.0)),
                       ("background patch CHROM, 4-12 Hz only", (G >= 4.0) & (G <= 12.0))):
        X = np.stack(d.bg.values); X = X[:, mask] if mask is not None else X
        y = (d.kind == "fake").values.astype(int); tr, te = (d.split == "train").values, (d.split == "test").values
        sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X[tr]), y[tr])
        p = clf.predict_proba(sc.transform(X[te]))[:, 1]
        v = pd.DataFrame(dict(key=d.key.values[te], method=np.where(y[te] == 1, d.method.values[te], "real"), label=y[te], score=p)).groupby(["key", "method", "label"], as_index=False).score.mean()
        pm = P3.per_method_auc(v); lo, hi = P3.boot(v, 50 if a.dry else 1000)
        out.append(dict(variant=name, auc=float(np.mean(list(pm.values()))), ci_lo=lo, ci_hi=hi, n_test_fake=int((v.label == 1).sum()), n_test_real=int((v.label == 0).sum()),
                        n_train_windows=int(tr.sum()), seeds="none (deterministic logistic regression)", per_method={k: round(x, 4) for k, x in pm.items()}))
    O = pd.DataFrame(out); VD.mkdir(parents=True, exist_ok=True); L.write_csv_atomic(VD / f"v2b_p3_background_bands{'_dry' if a.dry else ''}.csv", O)
    print(O.drop(columns=["per_method"]).round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--spec"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    {"train": cmd_train, "boot": cmd_boot, "p3bg": cmd_p3bg}[a.cmd](a)


if __name__ == "__main__":
    main()

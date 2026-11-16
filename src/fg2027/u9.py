#!/usr/bin/env python3
"""
u9.py — U9: R9 (standard detectors on the strict identity-disjoint protocol) under MATCHED sampling (one window per video =
frames 0–159, real and fake; videos < 160 frames excluded). Strict identity split (fglib.csv_split 'strict'); test = the 9 test
identities; test reals = Celeb-real of the test identities (as R9). Subsets: all22 (all Celeb-DF++ methods) and tf (the 7 talking-
face methods in train / test). 5 seeds.
  deep   clip_only (Fusion-B CLIP branch) and xception_only (l2.XceptionOnly, the Fusion-B Xception branch) on the MATCHED cache
         (T/root/cache: window-0 CLIP; T/root/L/xception_celeb.npz: window-0 Xception), FIXED 30 epochs (fglib.train_fixed, as N3;
         no validation-based selection); training batches of size 1 skipped (BatchNorm guard, as U2)
  trace  face CHROM and RhythmFormer 1D ResNets on the R1 matched rows (r_lib: TF native + F2; reals de-duplicated), fixed 30 epochs
  report per category (FS, FR, TF) and all: AUC, PR-AUC, EER, F1 (r_eval.metrics, seed mean ± sd) with the 1,000-resample video-
         level 95% CI of the seed-mean AUC (r_eval.video_boot), on the COMMON test videos of the four detectors, next to the original
         R9 (R/r9_results.csv) → U/u9_results.csv
Outputs: C/raw/U9/strict_<subset>/<model>/s<seed>.*
"""

import argparse
import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

import fglib as L
import night_lib as N

UD = L.FG / "U"; TR = L.FG / "T" / "root"
TF = [m for c, m in L.METHOD_ORDER if c == "TF"]


def deep(spec, dry):
    import l2
    import t_root
    L.CACHE = TR / "cache"; l2.XCACHE = TR / "L" / "xception_celeb.npz"; L._epoch = t_root._epoch_skip_singleton
    meta, W, D, Cc = L.load_cache("celeb")
    sp, _ = L.csv_split(meta, "strict"); sp = sp.values
    keep = np.ones(len(meta), bool)
    if spec["subset"] == "tf": keep = (meta.kind.values == "real") | meta.method.isin(TF).values
    trmask = keep & (sp == "train")
    temask = keep & (sp == "test") & ((meta.kind.values == "fake") | (meta.method.values == "Celeb-real"))
    if dry:
        u = meta.stem[trmask].drop_duplicates(); ks = set(u.sample(n=min(3000, len(u)), random_state=0)); trmask = trmask & meta.stem.isin(ks).values
    C = Cc
    if spec["model"] == "xception_only":
        need = meta.stem[trmask | temask].unique(); xf = l2.xception_feats(need); have = np.array([s in xf for s in meta.stem.values])
        trmask, temask = trmask & have, temask & have
        C = np.zeros((len(meta), 2048), np.float32); idx = np.where(trmask | temask)[0]; C[idx] = np.stack([xf[s] for s in meta.stem.values[idx]])
    tr, sc = L.assemble(np.where(trmask)[0], W, D, C, meta); te, _ = L.assemble(np.where(temask)[0], W, D, C, meta, sc)
    L.seed_all(spec["seed"])
    model = (l2.XceptionOnly() if spec["model"] == "xception_only" else L.MODELS[spec["model"]]()).to(L.DEVICE)
    model, info = L.train_fixed(model, tr, spec["seed"], n_epochs=1 if dry else 30)
    p = torch.sigmoid(L.predict(model, te)).cpu().numpy(); ti = np.where(temask)[0]
    v = N.video_table(meta.stem.values[ti], meta.kind.values[ti], np.where(meta.kind.values[ti] == "real", "real", meta.method.values[ti]), p)
    return v, dict(subset=spec["subset"], cache="matched (window 0)", training="fixed 30 epochs (as N3), no validation",
                   n_train_videos=int(meta.stem[trmask].nunique()), n_test_real=int((v.label == 0).sum()), n_test_fake=int((v.label == 1).sum()))


def trace(spec, dry):
    import r_lib as R
    sig = spec["signal"]; nat = R.rows("native", sig, "plain")
    if spec["subset"] == "tf":
        tr = [r for r in nat if r[3] == "train"]; te = [r for r in nat if r[3] == "test"]
    else:
        fs = R.rows("f_native", sig, "plain"); seen = {r[0] for r in nat if r[1] == "real"}
        both = nat + [r for r in fs if not (r[1] == "real" and r[0] in seen)]
        tr = [r for r in both if r[3] == "train"]; te = [r for r in both if r[3] == "test"]
    a = lambda rr: (np.array([r[0] for r in rr]), np.array([r[1] for r in rr]), np.array([r[2] for r in rr]), np.stack([r[4] for r in rr]).astype(np.float32))
    k, kd, me, X = a(tr); k2, kd2, me2, X2 = a(te)
    m = N.train_resnet(X, (kd == "fake").astype(np.float32), spec["seed"], epochs=1 if dry else 30)
    v = N.video_table(k2, kd2, np.where(kd2 == "real", "real", me2), N.predict_resnet(m, X2))
    return v, dict(subset=spec["subset"], sampling="R1 matched rows (window 0)", training="fixed 30 epochs",
                   n_train_videos=int(len(set(k))), n_test_real=int((v.label == 0).sum()), n_test_fake=int((v.label == 1).sum()))


def cmd_report(a):
    import r_eval as E
    base = L.FG / "C" / ("raw_dry" if a.dry else "raw") / "U9"; runs = {}
    for d in sorted(base.glob("strict_*/*")):
        g = E.load_dir(d)
        if g: runs[(d.parent.name.split("_", 1)[1], d.name)] = g
    orig = pd.read_csv(L.FG / "R" / "r9_results.csv"); orig = orig[orig.scope == "common test videos"]
    keys_of = lambda g: set().union(*[set(df.key) for df in g.values()]); out = []
    for subset in ("all22", "tf"):
        mine = {m: g for (s, m), g in runs.items() if s == subset}
        if not mine: continue
        common = set.intersection(*[keys_of(g) for g in mine.values()])
        for model, g in mine.items():
            gg = {m: df[df.key.isin(common)] for m, df in g.items()}
            for cat in ("FS", "FR", "TF", "all"):
                sub = {m: df for m, df in gg.items() if (cat == "all" or L.CAT_OF.get(m) == cat) and (df.label == 1).any() and (df.label == 0).any()}
                if not sub: continue
                r = E.metrics(sub)[0]; r.pop("n_methods", None); ci = E.video_boot(sub, B=100 if a.dry else 1000)
                o = orig[(orig.subset == subset) & (orig.model == model) & (orig.category == cat)]
                out.append(dict(subset=subset, model=model, category=cat, n_methods=len(sub), auc_mean=r["auc_mean"], auc_sd=r["auc_sd"],
                                ci_lo=ci["video_ci_lo"], ci_hi=ci["video_ci_hi"], prauc_fake=r["prauc_fake_mean"], eer=r["eer_mean"], f1=r["f1_mean"],
                                n_test_real=int((next(iter(sub.values())).label == 0).sum()), n_test_fake=int(sum((df.label == 1).sum() for df in sub.values())),
                                orig_R9_auc=float(o.auc_mean.iloc[0]) if len(o) else np.nan))
    d = pd.DataFrame(out); UD.mkdir(parents=True, exist_ok=True); L.write_csv_atomic(UD / f"u9_results{'_dry' if a.dry else ''}.csv", d)
    print(d.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--spec"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.cmd == "report": return cmd_report(a)
    spec = json.loads(a.spec); torch.set_num_threads(2); L.set_determinism()
    v, extra = deep(spec, a.dry) if a.cmd == "deep" else trace(spec, a.dry)
    name = spec["model"] if a.cmd == "deep" else f"resnet1d_{spec['signal']}"
    aucs = N.write_run("U9", f"strict_{spec['subset']}", name, spec["seed"], v, extra=extra, dry=a.dry)
    print("OK", a.cmd, spec, round(float(np.nanmean(list(aucs.values()))), 4), extra["n_test_real"], extra["n_test_fake"])


if __name__ == "__main__":
    main()

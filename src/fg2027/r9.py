#!/usr/bin/env python3
"""
r9.py — R9 standard frame detectors on the same strict identity-disjoint protocol as the trace detectors.
  deep   --spec {model: xception_only|clip_only, subset: all22|tf, seed}
         Celeb-DF++ feature cache (the E1/E2 rows), strict identity split (fglib.csv_split 'strict' = run_one iddisj_strict:
         train / val / test identities; test = the 9 test identities). subset tf: fakes of the 7 talking-face methods only
         (train, val and test); reals unchanged. Validation identities are used only for early stopping (fglib.train_early_stop,
         patience 5, val video AUC), exactly as run_one iddisj_strict. xception_only = l2.XceptionOnly on data/xception_features
         (the Fusion-B Xception branch, as L2); clip_only = Fusion-B CLIP branch (fglib.MODELS).
         Test reals: Celeb-real videos of the test identities (YouTube-real carries no celebrity identity; excluded so the
         real test set equals the trace detectors').
  trace  --spec {signal: chrom|rppg, subset: all22|tf, seed}   PulseGuard 1D ResNet (fixed 30 epochs, no validation), C traces:
         all22 trains on TF native + F (FS/FR) native training rows (j3.source_rows 'cdf'; F2 strict split, TF C2 identity split —
         one identity per TF file so loose == strict) and tests on native + f_native test rows; tf trains / tests on native only.
  report per model / subset / category (FS, FR, TF, all): AUC, PR-AUC (fake-positive), EER, F1 at the EER threshold (r_eval),
         mean ± sd over 5 seeds, on (a) each model's own test set and (b) the COMMON test videos (in both the feature cache and
         the trace sample) → R/r9_results.csv
Outputs: C/raw/R9/strict_<subset>/<model>/s<seed>.*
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

RD = L.FG / "R"
DRY = False
TF = [m for c, m in L.METHOD_ORDER if c == "TF"]


def deep(spec, dry):
    import l2
    meta, W, D, Cc = L.load_cache("celeb")
    sp, path = L.csv_split(meta, "strict"); sp = sp.values
    keep = np.ones(len(meta), bool)
    if spec["subset"] == "tf": keep = (meta.kind.values == "real") | meta.method.isin(TF).values
    trmask, vamask = keep & (sp == "train"), keep & (sp == "val")
    temask = keep & (sp == "test") & ((meta.kind.values == "fake") | (meta.method.values == "Celeb-real"))
    if dry:
        u = meta.stem[trmask].drop_duplicates(); ks = set(u.sample(n=min(3000, len(u)), random_state=0)); trmask = trmask & meta.stem.isin(ks).values
    C = Cc
    if spec["model"] == "xception_only":
        need = meta.stem[trmask | vamask | temask].unique(); xf = l2.xception_feats(need)
        have = np.array([s in xf for s in meta.stem.values])
        trmask, vamask, temask = trmask & have, vamask & have, temask & have
        C = np.zeros((len(meta), 2048), np.float32); idx = np.where(trmask | vamask | temask)[0]
        C[idx] = np.stack([xf[s] for s in meta.stem.values[idx]])
    tr, sc = L.assemble(np.where(trmask)[0], W, D, C, meta)
    va, _ = L.assemble(np.where(vamask)[0], W, D, C, meta, sc)
    te, _ = L.assemble(np.where(temask)[0], W, D, C, meta, sc)
    L.seed_all(spec["seed"])
    model = (l2.XceptionOnly() if spec["model"] == "xception_only" else L.MODELS[spec["model"]]()).to(L.DEVICE)
    model, info = L.train_early_stop(model, tr, va, spec["seed"], n_epochs=1 if dry else 30)
    p = torch.sigmoid(L.predict(model, te)).cpu().numpy()
    ti = np.where(temask)[0]
    v = N.video_table(meta.stem.values[ti], meta.kind.values[ti], np.where(meta.kind.values[ti] == "real", "real", meta.method.values[ti]), p)
    extra = dict(split=str(path), subset=spec["subset"], n_train_videos=int(meta.stem[trmask].nunique()), n_val_videos=int(meta.stem[vamask].nunique()),
                 n_test_real=int((v.label == 0).sum()), n_test_fake=int((v.label == 1).sum()), selected_epoch=info.get("selected_epoch"),
                 validation_use="early stopping only (val identities)", test_reals="Celeb-real, test identities")
    return v, extra


def trace(spec, dry):
    import j3
    sig = spec["signal"]
    if spec["subset"] == "tf":
        tr = [r for r in j3.rows_of("native", sig) if r[3] == "train"]; te = [r for r in j3.rows_of("native", sig) if r[3] == "test"]
    else:
        tr = j3.source_rows("cdf", sig)
        a = [r for r in j3.rows_of("native", sig) if r[3] == "test"]; seen = {r[0] for r in a if r[1] == "real"}
        te = a + [r for r in j3.rows_of("f_native", sig) if r[3] == "test" and not (r[1] == "real" and r[0] in seen)]
    k, kd, me, X = j3.arr(tr)
    if dry:
        ix = np.random.RandomState(0).choice(len(X), min(len(X), 3000), replace=False); k, kd, me, X = k[ix], kd[ix], me[ix], X[ix]
    m = N.train_resnet(X, (kd == "fake").astype(np.float32), spec["seed"], epochs=1 if dry else 30)
    k2, kd2, me2, X2 = j3.arr(te)
    v = N.video_table(k2, kd2, np.where(kd2 == "real", "real", me2), N.predict_resnet(m, X2))
    extra = dict(subset=spec["subset"], n_train_videos=int(len(set(k))), n_test_real=int((v.label == 0).sum()), n_test_fake=int((v.label == 1).sum()),
                 validation_use="none (fixed 30 epochs)", test_reals="Celeb-real, test identities")
    return v, extra


def cmd_report():
    import r_eval as E
    base = L.FG / "C" / ("raw_dry" if DRY else "raw") / "R9"
    runs = {}
    for d in sorted(base.glob("strict_*/*")):
        g = E.load_dir(d)
        if g: runs[(d.parent.name.split("_", 1)[1], d.name)] = g
    def keys_of(g): return set().union(*[set(df.key) for df in g.values()])
    out = []
    for subset in ("all22", "tf"):
        mine = {m: g for (s, m), g in runs.items() if s == subset}
        if not mine: continue
        common = set.intersection(*[keys_of(g) for g in mine.values()])
        for model, g in mine.items():
            for scope, filt in (("own test set", None), ("common test videos", common)):
                gg = {m: df[df.key.isin(filt)] for m, df in g.items()} if filt is not None else g
                for cat in ("FS", "FR", "TF", "all"):
                    sub = {m: df for m, df in gg.items() if cat == "all" or L.CAT_OF.get(m) == cat}
                    sub = {m: df for m, df in sub.items() if (df.label == 1).any() and (df.label == 0).any()}
                    if not sub: continue
                    r = E.metrics(sub)[0]; r.pop("n_methods", None)
                    out.append(dict(subset=subset, model=model, scope=scope, category=cat, n_methods=len(sub),
                                    n_test_real=int((next(iter(sub.values())).label == 0).sum()),
                                    n_test_fake=int(sum((df.label == 1).sum() for df in sub.values())), **r))
    d = pd.DataFrame(out); L.write_csv_atomic(RD / f"r9_results{'_dry' if DRY else ''}.csv", d)
    print(d.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--spec"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); RD.mkdir(parents=True, exist_ok=True)
    global DRY; DRY = a.dry
    if a.cmd == "report": return cmd_report()
    spec = json.loads(a.spec); torch.set_num_threads(2); L.set_determinism()
    v, extra = deep(spec, a.dry) if a.cmd == "deep" else trace(spec, a.dry)
    name = spec["model"] if a.cmd == "deep" else f"resnet1d_{spec['signal']}"
    aucs = N.write_run("R9", f"strict_{spec['subset']}", name, spec["seed"], v, extra=extra, dry=a.dry)
    print("OK", a.cmd, spec, round(float(np.nanmean(list(aucs.values()))), 4), extra.get("n_test_real"), extra.get("n_test_fake"))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
s2.py — S2: the P2 source test under matched temporal sampling (one window per video = frames 0–159; videos < 160 frames out).
Families as P2: tf = TF C2 sample (native, identity split); cdf = Celeb-DF++ all categories (TF native + FS/FR F2, strict split;
Celeb-real de-duplicated by key). Models (5 seeds):
  face CHROM, background CHROM, face green  PulseGuard 1D ResNet, fixed 30 epochs (r_lib traces of window 0)
  clip_only                                 Fusion-B CLIP branch, early stopping on validation identities (as P2), on window-0
                                            CLIP features (S/clip, s_clip.py); trained on the SAME matched videos as the traces
                                            (the original cdf CLIP model used the whole feature cache; logged)
Every model sees the identical matched video set (trace extraction ok, >= 160 frames, RhythmFormer window 0 available, window-0
CLIP feature available). Threshold = EER of the model's own test set (test identities). Scored without retraining, window 0
only: Celeb-real test videos, YouTube-real (no identity label; every matched video), FF++ real (official test split).
run → S/s2/<family>_<model>_s<seed>.csv ; aggregate → S/s2_summary.csv (+ s2_per_seed.csv): fraction of each real set called
fake (seed mean ± sd) and AUC Celeb-real test (0) vs other real set (1), seed mean ± sd with a 1,000-resample CI.
"""

import argparse
import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import fglib as L
import night_lib as N
import r_lib as R

SD = L.FG / "S"; OD = SD / "s2"; CL = SD / "clip"


def clip_ok(set_name, key): return (CL / set_name / f"{key}.npy").exists()


def matched(set_name, need_rf=True):
    vs = R.video_set(set_name, 160, need_rf=need_rf)
    return {k: v for k, v in vs.items() if clip_ok(set_name, k)}


def family_rows(fam, sig):
    nat = R.rows("native", sig, "plain", vs=matched("native"))
    if fam == "tf": return [r + ("native",) for r in nat]
    fs = R.rows("f_native", sig, "plain", vs=matched("f_native")); seen = {r[0] for r in nat if r[1] == "real"}
    return [r + ("native",) for r in nat] + [r + ("f_native",) for r in fs if not (r[1] == "real" and r[0] in seen)]


def held_out(sig):
    yt = R.rows("yt_native", sig, "plain", vs=matched("yt_native", need_rf=False))
    ff = [r for r in R.rows("g_native", sig, "plain", vs=matched("g_native", need_rf=False)) if r[1] == "real" and r[3] == "test"]
    return [("YouTube-real", yt, "yt_native"), ("FF++-real", ff, "g_native")]


def cmd_run(a):
    spec = json.loads(a.spec); torch.set_num_threads(2); L.set_determinism()
    fam, model_name, sd = spec["family"], spec["model"], spec["seed"]
    sig = "chrom" if model_name == "clip_only" else model_name
    src = family_rows(fam, sig)
    k = np.array([r[0] for r in src]); kd = np.array([r[1] for r in src]); me = np.array([r[2] for r in src]); sp = np.array([r[3] for r in src])
    tr, va, te = sp == "train", sp == "val", sp == "test"; y = (kd == "fake").astype(np.float32)
    if model_name == "clip_only":
        X = np.stack([np.load(CL / r[5] / f"{r[0]}.npy").astype(np.float32).reshape(-1) for r in src])
        z160, z64 = np.zeros((len(X), 160), np.float32), np.zeros((len(X), 64), np.float32)
        mk = lambda m: dict(W=z160[m], D=z64[m], C=X[m], L=y[m], S=k[m].tolist())
        L.seed_all(sd); model = L.MODELS["clip_only"]().to(L.DEVICE)
        model, _ = L.train_early_stop(model, mk(tr), mk(va), sd, n_epochs=1 if a.dry else 30)
        def pred(XX):
            a_ = dict(W=np.zeros((len(XX), 160), np.float32), D=np.zeros((len(XX), 64), np.float32), C=XX, L=np.zeros(len(XX), np.float32), S=[str(i) for i in range(len(XX))])
            return torch.sigmoid(L.predict(model, a_)).cpu().numpy()
    else:
        X = np.stack([r[4] for r in src]).astype(np.float32)
        model = N.train_resnet(X[tr], y[tr], sd, epochs=1 if a.dry else 30)
        pred = lambda XX: N.predict_resnet(model, XX)
    own = N.video_table(k[te], kd[te], me[te], pred(X[te])).assign(set="own_test")
    out = [own, own[own.kind == "real"].assign(set="Celeb-real-test")]
    for name, rr, st in held_out(sig):
        if not rr: continue
        kk = np.array([r[0] for r in rr])
        XX = (np.stack([np.load(CL / st / f"{x}.npy").astype(np.float32).reshape(-1) for x in kk]) if model_name == "clip_only"
              else np.stack([r[4] for r in rr]).astype(np.float32))
        out.append(pd.DataFrame(dict(key=kk, prob=pred(XX), kind="real", method=name, label=0, set=name)))
    d = pd.concat(out, ignore_index=True)
    OD.mkdir(parents=True, exist_ok=True)
    L.write_csv_atomic(OD / f"{fam}_{model_name}_s{sd}{'_dry' if a.dry else ''}.csv", d)
    print("OK", spec, d.groupby("set").size().to_dict(), "own AUC", round(roc_auc_score(own.label, own.prob), 4))


def training_counts():
    """CLIP training/validation video counts: original P2 models vs the matched-subset models of S2."""
    import c_train as T
    out = []
    rr = T.load_clip("native")                                   # original tf CLIP model (P2): C/clip/native, all C2 videos
    d = pd.DataFrame(dict(split=[r[3] for r in rr], kind=[r[1] for r in rr]))
    for (sp_, k_), n in d.groupby(["split", "kind"]).size().items(): out.append(dict(family="tf", version="original P2 (whole-video CLIP, all C2 videos)", split=sp_, kind=k_, n_videos=int(n)))
    meta, *_ = L.load_cache("celeb"); sp, _ = L.csv_split(meta, "strict"); sp = sp.where(meta.method != "YouTube-real", None)
    m = meta.assign(split=sp.values).dropna(subset=["split"]).drop_duplicates("stem")
    for (sp_, k_), n in m.groupby(["split", "kind"]).size().items(): out.append(dict(family="cdf", version="original P2 (full feature cache, strict split, YouTube-real removed)", split=sp_, kind=k_, n_videos=int(n)))
    for fam in ("tf", "cdf"):
        rr = family_rows(fam, "chrom")
        d = pd.DataFrame(dict(split=[r[3] for r in rr], kind=[r[1] for r in rr]))
        for (sp_, k_), n in d.groupby(["split", "kind"]).size().items(): out.append(dict(family=fam, version="S2 matched subset (window-0 CLIP; same videos as the trace models)", split=sp_, kind=k_, n_videos=int(n)))
    return pd.DataFrame(out)


def cmd_aggregate(a):
    rows, aucs, decs_l = [], {}, {}
    for f in sorted(OD.glob("*_s*.csv")):
        if f.name.endswith("_dry.csv") != a.dry: continue
        stem = f.stem.removesuffix("_dry"); fam, rest = stem.split("_", 1); mdl, sd = rest.rsplit("_s", 1)
        d = pd.read_csv(f); own = d[d.set == "own_test"]; thr = N.eer_threshold(own.label.values, own.prob.values)
        r = dict(family=fam, model=mdl, seed=int(sd), own_test_auc=roc_auc_score(own.label, own.prob))
        for s in ("Celeb-real-test", "YouTube-real", "FF++-real"):
            x = d[d.set == s]; r[f"frac_fake_{s}"] = float((x.prob >= thr).mean()) if len(x) else np.nan; r[f"n_{s}"] = len(x)
        rows.append(r)
        for s in ("Celeb-real-test", "YouTube-real", "FF++-real"):
            x = d[d.set == s].sort_values("key")
            if len(x): decs_l.setdefault((fam, mdl, s), []).append((x.prob.values >= thr).astype(float))
        for other in ("YouTube-real", "FF++-real"):
            x = pd.concat([d[d.set == "Celeb-real-test"].assign(y=0), d[d.set == other].assign(y=1)])
            if x.y.nunique() == 2: aucs.setdefault((fam, mdl, other), []).append(x.set_index("key")[["y", "prob"]])
    S = pd.DataFrame(rows); out = []
    decs = {k: np.stack(v) for k, v in decs_l.items() if len({len(x) for x in v}) == 1}
    for (fam, mdl), g in S.groupby(["family", "model"]):
        res = dict(family=fam, model=mdl, n_seeds=len(g), own_test_auc=g.own_test_auc.mean())
        for s in ("Celeb-real-test", "YouTube-real", "FF++-real"):
            res[f"frac_fake_{s}"] = g[f"frac_fake_{s}"].mean(); res[f"frac_fake_{s}_sd"] = g[f"frac_fake_{s}"].std(ddof=0); res[f"n_{s}"] = int(g[f"n_{s}"].iloc[0])
            dec = decs.get((fam, mdl, s))
            if dec is not None and dec.shape[1]:                   # 1,000-resample CI of the seed-mean fraction (resample videos)
                rs = np.random.RandomState(2027); n_ = dec.shape[1]
                bs = [dec[:, rs.randint(0, n_, n_)].mean() for _ in range(100 if a.dry else 1000)]
                res[f"frac_fake_{s}_ci"] = f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"
        for other in ("YouTube-real", "FF++-real"):
            per = aucs.get((fam, mdl, other), [])
            if not per: continue
            base = per[0][["y"]]; P_ = np.stack([p.loc[base.index, "prob"].values for p in per]); yv = base.y.values
            pts = [roc_auc_score(yv, P_[i]) for i in range(len(P_))]
            rs = np.random.RandomState(2027); i0, i1 = np.where(yv == 0)[0], np.where(yv == 1)[0]; bs = []
            for _ in range(100 if a.dry else 1000):
                ix = np.concatenate([rs.choice(i0, len(i0)), rs.choice(i1, len(i1))]); bs.append(np.mean([roc_auc_score(yv[ix], P_[i][ix]) for i in range(len(P_))]))
            res[f"auc_celeb_vs_{other}"] = float(np.mean(pts)); res[f"auc_celeb_vs_{other}_sd"] = float(np.std(pts))
            res[f"auc_celeb_vs_{other}_ci"] = f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"
        out.append(res)
    O = pd.DataFrame(out); sfx = "_dry" if a.dry else ""
    L.write_csv_atomic(SD / f"s2_summary{sfx}.csv", O); L.write_csv_atomic(SD / f"s2_per_seed{sfx}.csv", S)
    L.write_csv_atomic(SD / f"s2_training_counts{sfx}.csv", training_counts())
    print(O.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--spec"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "aggregate": cmd_aggregate}[a.cmd](a)


if __name__ == "__main__":
    main()

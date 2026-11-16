#!/usr/bin/env python3
"""
p2.py — P2: does a real-vs-fake detector behave as a source detector?

Models (retrained deterministically; the earlier runs did not save weights), 5 seeds:
  family tf   trained on the TF C2 sample (native), identity split — face CHROM, background CHROM, face green 1D ResNets
              (c_train windows, fixed 30 epochs) and clip_only (C/clip/native features, early stopping as c_train)
  family cdf  trained on Celeb-DF++ all categories, strict split — the three ResNets on j3's 'cdf' training rows (TF native
              + FS/FR f_native, Celeb-real de-duplicated), and clip_only on the feature cache with the strict split
              (YouTube-real REMOVED from train/val so that it stays a held-out real set; logged)
Scored without retraining:
  own test set  (fakes + Celeb-real test videos) → EER threshold per model/seed
  Celeb-real test videos (held-out identities), YouTube-real (all 300), FF++ real (official test split, 140)
  Trace inputs: C/extract npz (native / f_native / yt_native / g_native), per-window z-score, video = mean window prob.
  CLIP inputs: the Paper-2 CLIP store for YouTube-real and FF++ real (and for the cdf model's test set), C/clip/native for tf.
Outputs: P/p2/<family>_<model>_s<seed>.csv (per-video probabilities) ; aggregate → P/p2_summary.csv:
  fraction of each real set called fake at the EER threshold of the model's own test set (seed mean), and AUC of
  Celeb-real test (0) vs each other real set (1) with the fake-probability as score (seed-mean AUC, 1,000-resample CI).
"""

import argparse
import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

import c_lib as C
import c_train as T
import fglib as L
import j3
import night_lib as N

PD = L.FG / "P" / "p2"
_LAST_CLIP_MODEL = None
STORE = C.DATA / "clip_features"


def trace_real_rows(set_name, sig, split_filter=None):
    out = []
    g = None
    if set_name == "g_native":
        g = pd.read_csv(L.FG / "G" / "g_sample.csv", dtype={"stem": str}).set_index("key")
    for p in sorted((C.CX / "extract" / set_name).glob("*.npz")):
        z = np.load(p)
        if str(z["status"]) != "ok" or str(z["kind"]) != "real" or len(z["windows"]) == 0: continue
        key = str(z["key"])
        if g is not None and (key not in g.index or g.loc[key, "split"] != "test"): continue
        for i in range(len(z["windows"])):
            out.append((key, T.zscore(z[sig][i].astype(np.float32))))
    return out


def score_rows(model, rows):
    if not rows: return pd.DataFrame(columns=["key", "prob"])
    k = np.array([r[0] for r in rows]); X = np.stack([r[1] for r in rows]).astype(np.float32)
    p = N.predict_resnet(model, X)
    return pd.DataFrame(dict(key=k, prob=p)).groupby("key", as_index=False).prob.mean()


def run_trace(fam, sig, sd, dry):
    if fam == "tf":
        rr = T.load_windows("native", sig)
        tr = [r for r in rr if r[3] == "train"]; te = [r for r in rr if r[3] == "test"]
    else:
        tr = j3.source_rows("cdf", sig)
        te = [r for r in j3.rows_of("native", sig) if r[3] == "test"]
        seen = {r[0] for r in te if r[1] == "real"}
        te += [r for r in j3.rows_of("f_native", sig) if r[3] == "test" and not (r[1] == "real" and r[0] in seen)]
    X = np.stack([r[5] for r in tr]).astype(np.float32); y = np.array([r[1] == "fake" for r in tr], np.float32)
    m = N.train_resnet(X, y, sd, epochs=1 if dry else 30)
    k = np.array([r[0] for r in te]); kd = np.array([r[1] for r in te]); me = np.array([r[2] for r in te])
    own = N.video_table(k, kd, me, N.predict_resnet(m, np.stack([r[5] for r in te]).astype(np.float32))).assign(set="own_test")
    yt = score_rows(m, trace_real_rows("yt_native", sig)).assign(set="YouTube-real", kind="real", method="YouTube-real", label=0)
    ff = score_rows(m, trace_real_rows("g_native", sig)).assign(set="FF++-real", kind="real", method="FF++-real", label=0)
    cr = own[own.kind == "real"].assign(set="Celeb-real-test")
    return pd.concat([own, cr, yt, ff], ignore_index=True)


def clip_store(key, grp):
    if grp == "YouTube-real": return STORE / "celeb" / "YouTube-real" / f"{key}.npy"
    if grp == "FF++-real": return STORE / "ff" / "original" / f"{key.split('__')[1]}.npy"
    return None


def clip_predict(model, X):
    z160, z64 = np.zeros((len(X), 160), np.float32), np.zeros((len(X), 64), np.float32)
    a = dict(W=z160, D=z64, C=X.astype(np.float32), L=np.zeros(len(X), np.float32), S=[str(i) for i in range(len(X))])
    return torch.sigmoid(L.predict(model, a)).cpu().numpy()


def run_clip(fam, sd, dry):
    L.seed_all(sd)
    if fam == "tf":
        rr = T.load_clip("native")
        keys = np.array([r[0] for r in rr]); kinds = np.array([r[1] for r in rr]); meth = np.array([r[2] for r in rr])
        sp = np.array([r[3] for r in rr]); X = np.stack([r[5] for r in rr]).astype(np.float32)
        W = np.zeros((len(X), 160), np.float32); D = np.zeros((len(X), 64), np.float32)
        def mk(m): return dict(W=W[m], D=D[m], C=X[m], L=(kinds[m] == "fake").astype(np.float32), S=keys[m].tolist())
        model = L.MODELS["clip_only"]().to(L.DEVICE)
        model, _ = L.train_early_stop(model, mk(sp == "train"), mk(sp == "val"), sd, n_epochs=1 if dry else 30)
        te = sp == "test"
        own = N.video_table(keys[te], kinds[te], meth[te], torch.sigmoid(L.predict(model, mk(te))).cpu().numpy())
    else:
        meta, Wc, Dc, Cc = L.load_cache("celeb")
        sp, _ = L.csv_split(meta, "strict")
        sp = sp.where(meta.method != "YouTube-real", None)          # YouTube-real held out entirely
        idx = {s: np.where(sp.values == s)[0] for s in ("train", "val", "test")}
        tr, sc = L.assemble(idx["train"], Wc, Dc, Cc, meta); va, _ = L.assemble(idx["val"], Wc, Dc, Cc, meta, sc)
        te, _ = L.assemble(idx["test"], Wc, Dc, Cc, meta, sc)
        model = L.MODELS["clip_only"]().to(L.DEVICE)
        model, _ = L.train_early_stop(model, tr, va, sd, n_epochs=1 if dry else 30)
        ti = idx["test"]
        own = N.video_table(meta.stem.values[ti], meta.kind.values[ti], np.where(meta.kind.values[ti] == "real", "real", meta.method.values[ti]),
                            torch.sigmoid(L.predict(model, te)).cpu().numpy())
    global _LAST_CLIP_MODEL
    _LAST_CLIP_MODEL = model                                    # exposed for q1_detect.py (no change to P2 outputs)
    own = own.assign(set="own_test")
    cr = own[own.kind == "real"].assign(set="Celeb-real-test")
    outs = [own, cr]
    for grp, keys_ in (("YouTube-real", sorted(p.stem for p in (STORE / "celeb" / "YouTube-real").glob("*.npy"))),
                       ("FF++-real", sorted(r for r in pd.read_csv(L.FG / "G" / "g_sample.csv", dtype={"stem": str}).query("kind == 'real' and split == 'test'").key))):
        X = np.stack([np.load(clip_store(k, grp)).astype(np.float32).reshape(-1) for k in keys_])
        outs.append(pd.DataFrame(dict(key=keys_, prob=clip_predict(model, X))).assign(set=grp, kind="real", method=grp, label=0))
    return pd.concat(outs, ignore_index=True)


def cmd_run(a):
    spec = json.loads(a.spec); torch.set_num_threads(2); L.set_determinism()
    fam, mo, sd = spec["family"], spec["model"], spec["seed"]
    d = run_clip(fam, sd, a.dry) if mo == "clip_only" else run_trace(fam, mo, sd, a.dry)
    PD.mkdir(parents=True, exist_ok=True)
    L.write_csv_atomic(PD / f"{fam}_{mo}_s{sd}{'_dry' if a.dry else ''}.csv", d)
    print("OK", spec, d.groupby("set").size().to_dict())


def cmd_aggregate(a):
    from sklearn.metrics import roc_auc_score
    rows = []
    for f in sorted(PD.glob("*_s*.csv")):
        if f.name.endswith("_dry.csv"): continue
        fam, rest = f.stem.split("_", 1); mo, sd = rest.rsplit("_s", 1)
        d = pd.read_csv(f); own = d[d.set == "own_test"]
        thr = N.eer_threshold(own.label.values, own.prob.values)
        for s in ("Celeb-real-test", "YouTube-real", "FF++-real"):
            x = d[d.set == s]
            rows.append(dict(family=fam, model=mo, seed=int(sd), real_set=s, n=len(x), frac_called_fake=float((x.prob >= thr).mean()),
                             own_test_auc=float(roc_auc_score(own.label, own.prob)), thr=thr))
    R = pd.DataFrame(rows)
    out = []
    for (fam, mo), g in R.groupby(["family", "model"]):
        fl = {f"frac_fake_{s}": g[g.real_set == s].frac_called_fake.mean() for s in ("Celeb-real-test", "YouTube-real", "FF++-real")}
        fls = {f"frac_fake_{s}_sd": g[g.real_set == s].frac_called_fake.std(ddof=0) for s in ("Celeb-real-test", "YouTube-real", "FF++-real")}
        res = dict(family=fam, model=mo, own_test_auc=g.own_test_auc.mean(), **fl, **fls)
        for other in ("YouTube-real", "FF++-real"):
            per = {}
            for f in sorted(PD.glob(f"{fam}_{mo}_s*.csv")):
                if f.name.endswith("_dry.csv"): continue
                d = pd.read_csv(f)
                x = pd.concat([d[d.set == "Celeb-real-test"].assign(y=0), d[d.set == other].assign(y=1)])
                per[f.stem] = x.set_index("key")
            base = next(iter(per.values()))[["y"]]
            P = np.stack([v.loc[base.index, "prob"].values for v in per.values()])
            yv = base.y.values
            pt = np.mean([roc_auc_score(yv, P[i]) for i in range(len(P))])
            rs = np.random.RandomState(2027); i0, i1 = np.where(yv == 0)[0], np.where(yv == 1)[0]; bs = []
            for _ in range(1000):
                ix = np.concatenate([rs.choice(i0, len(i0)), rs.choice(i1, len(i1))])
                bs.append(np.mean([roc_auc_score(yv[ix], P[i][ix]) for i in range(len(P))]))
            res[f"auc_celeb_vs_{other}"] = pt; res[f"auc_celeb_vs_{other}_sd"] = float(np.std([roc_auc_score(yv, P[i]) for i in range(len(P))]))
            res[f"auc_celeb_vs_{other}_ci"] = f"[{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"
        out.append(res)
    O = pd.DataFrame(out)
    L.write_csv_atomic(L.FG / "P" / "p2_per_seed.csv", R); L.write_csv_atomic(L.FG / "P" / "p2_summary.csv", O)
    print(O.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--spec"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "aggregate": cmd_aggregate}[a.cmd](a)


if __name__ == "__main__":
    main()

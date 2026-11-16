#!/usr/bin/env python3
"""
t2.py — T2: causal tests J1a / J1b on models trained with MATCHED sampling (one window per video = frames 0–159, videos < 160
frames excluded, identical windowing for reals and fakes in training and test).
  models   fps25 1D ResNets (green, chrom, bg_green, bg_chrom, rppg) × 5 seeds on the R1 matched fps25 rows (r_lib; TF C2 split,
           fixed 30 epochs) → models/T2_fps25_<sig>_s<seed>.pt; test AUC checked against the R1 runs where they exist
  clip     window-0 CLIP (s_clip.frames_w0: frames 0,16,…,144; videos must decode >= 160 frames) for the TF fps30 C2 sample
           (training the C4-equivalent model) and the J1b videos in fps25 / j1b_ctl / j1b_mod → T/clip_t2/<variant>/<key>.npy
  clipmodel  clip_only on fps30 window-0 CLIP (C2 split, early stopping on validation identities, as C4) → models/T2_fps30_clip_only_s<seed>.pt
  j1a      J1a interventions (j1.trace design) on the matched fps25 TEST windows (raw traces before z-score): real 4–12 Hz noise at
           25/50/75/100% of the fakes' 4–12 Hz fraction (RandomState 2027), fake low-pass at 4/6/8 Hz; unmodified T2 models;
           AUC, real-as-fake / fake-as-real at the EER threshold of the unmodified test set, 1,000-resample CI → T/t2_j1a_results.csv
  j1b      J1b videos (J/j1b_sample.csv): traces = window 0 of C/extract/{fps25, j1b_ctl, j1b_mod} (videos with >= 160 frames only);
           CLIP = window-0 CLIP; T2 models; threshold = EER of the unmodified fps25 predictions → T/t2_j1b_results.csv
"""

import argparse
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

import c_lib as C
import c_train as T
import fglib as L
import night_lib as N
import r_lib as R

TD = L.FG / "T"; CL = TD / "clip_t2"
SIGNALS = ["green", "chrom", "bg_green", "bg_chrom", "rppg"]
VID = ["chrom", "bg_chrom", "rppg"]


def seeds(dry): return L.SEEDS_5[:1] if dry else L.SEEDS_5


def raw_rows(sig):
    vs = R.video_set("fps25", 160); orig = T.zscore
    try:
        T.zscore = lambda x: np.asarray(x, np.float32); rr = R.rows("fps25", sig, "plain", vs=vs)
    finally:
        T.zscore = orig
    return (np.array([r[0] for r in rr]), np.array([r[1] for r in rr]), np.array([r[2] for r in rr]), np.array([r[3] for r in rr]),
            np.stack([r[4] for r in rr]).astype(np.float32))


def load(name):
    m = T.Waveform1DResNet(dropout=0.5).to(L.DEVICE); m.load_state_dict(torch.load(N.MODELS_DIR / f"{name}.pt", map_location=L.DEVICE)); m.eval(); return m


def cmd_models(a):
    L.set_determinism(); torch.set_num_threads(2); ver = []
    for sig in ([a.signal] if a.signal else SIGNALS):
        k, kd, me, sp, Xr = raw_rows(sig); X = np.stack([N.zs(x) for x in Xr]); y = (kd == "fake").astype(np.float32)
        tr, te = sp == "train", sp == "test"
        for sd in seeds(a.dry):
            m = N.train_resnet(X[tr], y[tr], sd, epochs=1 if a.dry else 30)
            v = N.video_table(k[te], kd[te], me[te], N.predict_resnet(m, X[te])); new = float(np.nanmean(list(N.per_method_auc(v).values())))
            st = L.FG / "C" / "raw" / "R1" / "tf_fps25" / f"resnet1d_{sig}_plain" / f"s{sd}.csv"
            old = float(pd.read_csv(st).auc.mean()) if st.exists() and not a.dry else np.nan
            N.save_model(m, f"T2_fps25_{sig}_s{sd}" + ("_dry" if a.dry else ""))
            ver.append(dict(model=f"T2_fps25_{sig}_s{sd}", test_auc=new, R1_auc=old, abs_diff=abs(new - old)))
    L.write_csv_atomic(TD / f"t2_model_verification_{a.signal or 'all'}{'_dry' if a.dry else ''}.csv", pd.DataFrame(ver)); print(pd.DataFrame(ver).to_string(index=False))


def clip_jobs(dry):
    s = pd.read_csv(C.CX / "c2b_sample.csv")
    js = [("fps30", r.key, str(C.NORM_DIR / "fps30" / r.relpath)) for r in s.itertuples()]
    jb = pd.read_csv(L.FG / "J" / "j1b_sample.csv")
    js += [(v, r.key, str(C.NORM_DIR / v / r.relpath)) for v in ("fps25", "j1b_ctl", "j1b_mod") for r in jb.itertuples()]
    if dry:
        sp = dict(zip(s.key, s.split)); kd = dict(zip(s.key, s.kind)); cnt, sel = {}, []
        for j in js:
            g = (j[0], kd.get(j[1]), sp.get(j[1]))
            if cnt.get(g, 0) < 4: sel.append(j); cnt[g] = cnt.get(g, 0) + 1
        js = sel
    return js


def cmd_clip(a):
    import clip
    import cv2
    import s_clip
    torch.set_num_threads(2); model, prep = clip.load("ViT-L/14", device="cuda")
    for v, key, path in clip_jobs(a.dry)[a.shard::a.nshards]:
        o = CL / v / f"{key}.npy"
        if o.exists(): continue
        o.parent.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(path); n = 0
        while n < 160 and cap.read()[0]: n += 1
        cap.release()
        if n < 160: continue                                       # matched rule: >= 160 frames
        ims, _ = s_clip.frames_w0(path)
        if len(ims) < 10: continue
        with torch.no_grad():
            f = model.encode_image(torch.stack([prep(im) for im in ims]).cuda()).float().mean(0).cpu().numpy()
        tmp = o.with_name(o.name + ".tmp.npy"); np.save(tmp, f.astype(np.float32)); tmp.replace(o)
    print("t2 clip done", a.shard)


def cmd_clipmodel(a):
    L.set_determinism(); torch.set_num_threads(2)
    s = pd.read_csv(C.CX / "c2b_sample.csv"); s = s[[(CL / "fps30" / f"{k}.npy").exists() for k in s.key]]
    X = np.stack([np.load(CL / "fps30" / f"{k}.npy") for k in s.key]).astype(np.float32); y = (s.kind.values == "fake").astype(np.float32)
    keys = s.key.values; sp = s.split.values; meth = np.where(s.kind == "fake", s.method, "Celeb-real")
    z160, z64 = np.zeros((len(X), 160), np.float32), np.zeros((len(X), 64), np.float32)
    mk = lambda m: dict(W=z160[m], D=z64[m], C=X[m], L=y[m], S=keys[m].tolist()); ver = []
    for sd in seeds(a.dry):
        L.seed_all(sd); m = L.MODELS["clip_only"]().to(L.DEVICE)
        m, _ = L.train_early_stop(m, mk(sp == "train"), mk(sp == "val"), sd, n_epochs=1 if a.dry else 30)
        te = sp == "test"; p = torch.sigmoid(L.predict(m, mk(te))).cpu().numpy()
        v = N.video_table(keys[te], s.kind.values[te], meth[te], p)
        ver.append(dict(model=f"T2_fps30_clip_only_s{sd}", test_auc=float(np.nanmean(list(N.per_method_auc(v).values()))), n_train=int((sp == "train").sum())))
        N.save_model(m, f"T2_fps30_clip_only_s{sd}" + ("_dry" if a.dry else ""))
    L.write_csv_atomic(TD / f"t2_clipmodel{'_dry' if a.dry else ''}.csv", pd.DataFrame(ver)); print(pd.DataFrame(ver).to_string(index=False))


def boot_ci(g, dry):
    from j1 import fast_auc
    piv = g.pivot_table(index=["key", "label"], columns="seed", values="prob").reset_index()
    lab = piv.label.values; P = piv.drop(columns=["key", "label"]).values
    rs = np.random.RandomState(2027); i0, i1 = np.where(lab == 0)[0], np.where(lab == 1)[0]; bs = []
    for _ in range(100 if dry else 1000):
        ix = np.concatenate([rs.choice(i0, len(i0)), rs.choice(i1, len(i1))]); bs.append(np.mean([fast_auc(lab[ix], P[ix, j]) for j in range(P.shape[1])]))
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(piv)


def cmd_j1a(a):
    from j1 import fast_auc
    L.set_determinism(); torch.set_num_threads(2); rows, vids = [], []; fs = 25.0
    for sig in SIGNALS:
        k_, kd_, md_, sp, Xa = raw_rows(sig); te = sp == "test"; k, kd, md, Xr = k_[te], kd_[te], md_[te], Xa[te]
        fake_frac = float(np.mean([N.band_fraction(x, fs, 4, 12) for x in Xr[kd == "fake"]]))
        real_frac = float(np.mean([N.band_fraction(x, fs, 4, 12) for x in Xr[kd == "real"]]))
        conds = [("none", None)] + [(f"real_noise_{int(l * 100)}pct", l) for l in (0.25, 0.5, 0.75, 1.0)] + [(f"fake_lowpass_{fc}Hz", fc) for fc in (4, 6, 8)]
        variants = {}
        for cname, par in conds:
            X2 = Xr.copy()
            if cname.startswith("real_noise"):
                rng = np.random.RandomState(2027)
                for i in np.where(kd == "real")[0]: X2[i] = N.add_band_noise(Xr[i], fs, 4, 12, par * fake_frac, rng)
            elif cname.startswith("fake_lowpass"):
                for i in np.where(kd == "fake")[0]: X2[i] = N.lowpass(Xr[i], fs, par)
            variants[cname] = np.stack([N.zs(x) for x in X2])
            rows.append(dict(signal=sig, condition=cname, level=par, real_4_12_frac_after=float(np.mean([N.band_fraction(x, fs, 4, 12) for x in X2[kd == "real"]])),
                             real_4_12_frac_before=real_frac, fake_4_12_frac=fake_frac))
        for sd in seeds(a.dry):
            m = load(f"T2_fps25_{sig}_s{sd}" + ("_dry" if a.dry else ""))
            base = N.video_table(k, kd, md, N.predict_resnet(m, variants["none"])); thr = N.eer_threshold(base.label, base.prob)
            for cname, Xv in variants.items():
                vids.append(N.video_table(k, kd, md, N.predict_resnet(m, Xv)).assign(signal=sig, seed=sd, condition=cname, thr=thr))
    V = pd.concat(vids, ignore_index=True); sfx = "_dry" if a.dry else ""
    L.write_csv_atomic(TD / f"t2_j1a_video_preds{sfx}.csv", V); res = []
    for (sig, cname), g in V.groupby(["signal", "condition"]):
        ps = pd.DataFrame([dict(auc=fast_auc(gs.label, gs.prob), real_as_fake=float((gs[gs.label == 0].prob >= gs.thr.iloc[0]).mean()),
                                fake_as_real=float((gs[gs.label == 1].prob < gs.thr.iloc[0]).mean())) for _, gs in g.groupby("seed")])
        lo, hi, n = boot_ci(g, a.dry)
        res.append(dict(signal=sig, condition=cname, auc_mean=ps.auc.mean(), auc_seed_std=ps.auc.std(ddof=0), ci_lo=lo, ci_hi=hi,
                        real_as_fake=ps.real_as_fake.mean(), fake_as_real=ps.fake_as_real.mean(), n_videos=n,
                        n_real=int((g.drop_duplicates("key").label == 0).sum()), n_fake=int((g.drop_duplicates("key").label == 1).sum())))
    out = pd.DataFrame(res).merge(pd.DataFrame(rows), on=["signal", "condition"], how="left")
    L.write_csv_atomic(TD / f"t2_j1a_results{sfx}.csv", out); print(out.round(3).to_string(index=False))


def cmd_j1b(a):
    from j1 import fast_auc
    L.set_determinism(); torch.set_num_threads(2)
    s = pd.read_csv(L.FG / "J" / "j1b_sample.csv"); vids = []
    for variant in ("fps25", "j1b_ctl", "j1b_mod"):
        for sig in VID:
            rows = []
            for r in s.itertuples():
                f = C.CX / "extract" / variant / f"{r.key}.npz"
                if not f.exists(): continue
                z = np.load(f)
                if str(z["status"]) != "ok" or int(z["n_read"]) < 160 or 0 not in z["windows"].tolist(): continue
                rows.append((r.key, r.kind, r.method, N.zs(z[sig][z["windows"].tolist().index(0)].astype(np.float32))))
            if not rows: continue
            keys = np.array([x[0] for x in rows]); kinds = np.array([x[1] for x in rows]); methods = np.array([x[2] for x in rows]); X = np.stack([x[3] for x in rows])
            for sd in seeds(a.dry):
                m = load(f"T2_fps25_{sig}_s{sd}" + ("_dry" if a.dry else ""))
                vids.append(N.video_table(keys, kinds, methods, N.predict_resnet(m, X)).assign(variant=variant, signal=sig, seed=sd))
        ks = [k for k in s.key if (CL / variant / f"{k}.npy").exists()]
        if ks:
            sub = s.set_index("key").loc[ks]; Xc = np.stack([np.load(CL / variant / f"{k}.npy") for k in ks]).astype(np.float32)
            for sd in seeds(a.dry):
                m = L.MODELS["clip_only"]().to(L.DEVICE)
                m.load_state_dict(torch.load(N.MODELS_DIR / (f"T2_fps30_clip_only_s{sd}" + ("_dry" if a.dry else "") + ".pt"), map_location=L.DEVICE))
                a_ = dict(W=np.zeros((len(Xc), 160), np.float32), D=np.zeros((len(Xc), 64), np.float32), C=Xc, L=np.zeros(len(Xc), np.float32), S=ks)
                p = torch.sigmoid(L.predict(m, a_)).cpu().numpy()
                vids.append(N.video_table(np.array(ks), sub.kind.values, sub.method.values, p).assign(variant=variant, signal="clip", seed=sd))
    V = pd.concat(vids, ignore_index=True); sfx = "_dry" if a.dry else ""
    L.write_csv_atomic(TD / f"t2_j1b_video_preds{sfx}.csv", V); res = []
    for (sig, sd), g in V.groupby(["signal", "seed"]):
        base = g[g.variant == "fps25"]; thr = N.eer_threshold(base.label, base.prob) if base.label.nunique() == 2 else 0.5
        for variant, gv in g.groupby("variant"):
            res.append(dict(signal=sig, seed=sd, variant=variant, auc=fast_auc(gv.label, gv.prob), real_mean_prob=gv[gv.label == 0].prob.mean(),
                            fake_mean_prob=gv[gv.label == 1].prob.mean(), real_as_fake=float((gv[gv.label == 0].prob >= thr).mean()),
                            fake_as_real=float((gv[gv.label == 1].prob < thr).mean()), n_real=int((gv.label == 0).sum()), n_fake=int((gv.label == 1).sum())))
    Rr = pd.DataFrame(res); out = []
    for (sig, variant), g in Rr.groupby(["signal", "variant"]):
        lo, hi, _ = boot_ci(V[(V.signal == sig) & (V.variant == variant)], a.dry)
        out.append(dict(signal=sig, variant=variant, auc=g.auc.mean(), auc_seed_std=g.auc.std(ddof=0), ci_lo=lo, ci_hi=hi,
                        real_as_fake=g.real_as_fake.mean(), fake_as_real=g.fake_as_real.mean(), n_real=int(g.n_real.iloc[0]), n_fake=int(g.n_fake.iloc[0])))
    O = pd.DataFrame(out); L.write_csv_atomic(TD / f"t2_j1b_results{sfx}.csv", O); print(O.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--signal"); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); TD.mkdir(parents=True, exist_ok=True)
    {"models": cmd_models, "clip": cmd_clip, "clipmodel": cmd_clipmodel, "j1a": cmd_j1a, "j1b": cmd_j1b}[a.cmd](a)


if __name__ == "__main__":
    import os
    main(); sys.stdout.flush(); sys.stderr.flush(); os._exit(0)

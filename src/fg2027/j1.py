#!/usr/bin/env python3
"""
j1.py — J1 causal intervention: does the high-frequency jitter drive the decision?

  models   retrain the D7 fps25 ResNets (green, chrom, bg_green, bg_chrom, rppg × 5 seeds) and the C4 clip_only fps30 models
           (5 seeds) with the exact original code; verify test AUC equals the stored run (deterministic); save state dicts.
  trace    J1a: on the fps25 TEST windows, (i) add zero-mean 4–12 Hz noise to real traces so their 4–12 Hz power fraction
           reaches 25/50/75/100% of the fakes' average, (ii) low-pass fake traces at 4, 6, 8 Hz. Unmodified models.
           Metrics per signal/seed/condition: video-level AUC, fraction of reals called fake, fraction of fakes called real,
           at the EER threshold of the unmodified test set; 1,000-resample bootstrap CI of the seed-mean AUC.
  make     J1b: build the 200-video set (all available fps25 test reals, ≤100, + 100 test fakes stratified by method) and
           write two re-encoded versions per video with the fps25 encoder settings at 25 fps:
             j1b_ctl  decode → unchanged → re-encode            (control for the extra encode)
             j1b_mod  reals: independent per-frame global RGB offset (Gaussian, per channel, dithered rounding) scaled so the
                      reals' frame-to-frame jitter matches the fakes' (from D2 fps25: mean |Δ frame mean|);
                      fakes: 3-frame temporal box filter (edge frames replicated)
  video    J1b: evaluate the saved D7 models (face CHROM, background CHROM, RhythmFormer) and the C4 clip_only model on the
           original fps25 files, j1b_ctl and j1b_mod (traces re-extracted with the C pipeline; CLIP with the 10-frame protocol).
Outputs: results/fg2027/J/j1*.csv
"""

import argparse
import json
import os
import subprocess
import sys
import zlib

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

import c_lib as C
import fglib as L
import night_lib as N

J = L.FG / "J"
SIGNALS = ["green", "chrom", "bg_green", "bg_chrom", "rppg"]
VID_SIGNALS = ["chrom", "bg_chrom", "rppg"]
ENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "23", "-g", "30", "-pix_fmt", "yuv420p", "-an", "-threads", "1"]


def seeds(dry): return L.SEEDS_5[:1] if dry else L.SEEDS_5


def fps25_arrays(signal):
    rows = N.load_raw("fps25", signal)
    keys = np.array([r[0] for r in rows]); kinds = np.array([r[1] for r in rows])
    methods = np.array([r[2] for r in rows]); splits = np.array([r[3] for r in rows])
    Xraw = np.stack([r[5] for r in rows]).astype(np.float32)
    return keys, kinds, methods, splits, Xraw


# ── models ────────────────────────────────────────────────────────────────────

def models(dry):
    J.mkdir(parents=True, exist_ok=True)
    L.set_determinism(); torch.set_num_threads(2)
    ver = []
    for sig in SIGNALS:
        keys, kinds, methods, splits, Xraw = fps25_arrays(sig)
        X = np.stack([N.zs(x) for x in Xraw]); y = (kinds == "fake").astype(np.float32)
        tr, te = splits == "train", splits == "test"
        for sd in seeds(dry):
            name = f"D7_fps25_{sig}_s{sd}" + ("_dry" if dry else "")
            m = N.train_resnet(X[tr], y[tr], sd, epochs=1 if dry else 30)
            v = N.video_table(keys[te], kinds[te], methods[te], N.predict_resnet(m, X[te]))
            new = float(np.nanmean(list(N.per_method_auc(v).values())))
            stored = C.CX / "raw" / "D7" / "tf_iddisj_fps25" / f"resnet1d_{sig}" / f"s{sd}.csv"
            old = float(pd.read_csv(stored).auc.mean()) if stored.exists() and not dry else np.nan
            N.save_model(m, name)
            ver.append(dict(model=name, retrained_auc=new, stored_auc=old, abs_diff=abs(new - old) if not np.isnan(old) else np.nan))
    # C4 clip_only fps30 (Fusion-B CLIP branch, early stopping) — exact c_train clip branch
    import c_train as T
    rows = T.load_clip("fps30")
    keys = np.array([r[0] for r in rows]); kinds = np.array([r[1] for r in rows]); methods = np.array([r[2] for r in rows])
    splits = np.array([r[3] for r in rows]); X = np.stack([r[5] for r in rows]).astype(np.float32); y = (kinds == "fake").astype(np.float32)
    z160, z64 = np.zeros((len(X), 160), np.float32), np.zeros((len(X), 64), np.float32)
    mk = lambda msk: dict(W=z160[msk], D=z64[msk], C=X[msk], L=y[msk], S=keys[msk].tolist())
    for sd in seeds(dry):
        L.seed_all(sd)
        m = L.MODELS["clip_only"]().to(L.DEVICE)
        m, _ = L.train_early_stop(m, mk(splits == "train"), mk(splits == "val"), sd, n_epochs=1 if dry else 30)
        p = torch.sigmoid(L.predict(m, mk(splits == "test"))).cpu().numpy()
        v = N.video_table(keys[splits == "test"], kinds[splits == "test"], methods[splits == "test"], p)
        new = float(np.nanmean(list(N.per_method_auc(v).values())))
        stored = C.CX / "raw" / "C4" / "tf_iddisj_fps30" / "clip_only" / f"s{sd}.csv"
        old = float(pd.read_csv(stored).auc.mean()) if stored.exists() and not dry else np.nan
        name = f"C4_fps30_clip_only_s{sd}" + ("_dry" if dry else "")
        N.save_model(m, name)
        ver.append(dict(model=name, retrained_auc=new, stored_auc=old, abs_diff=abs(new - old) if not np.isnan(old) else np.nan))
    out = pd.DataFrame(ver)
    L.write_csv_atomic(J / f"j1_model_verification{'_dry' if dry else ''}.csv", out)
    print(out.to_string(index=False))


def load_resnet(name):
    import c_train as T
    m = T.Waveform1DResNet(dropout=0.5).to(L.DEVICE)
    m.load_state_dict(torch.load(N.MODELS_DIR / f"{name}.pt", map_location=L.DEVICE)); m.eval()
    return m


# ── J1a trace-level ───────────────────────────────────────────────────────────

def fast_auc(lab, sc):
    lab = np.asarray(lab); sc = np.asarray(sc)
    order = sc.argsort(); ranks = np.empty(len(sc)); ranks[order] = np.arange(1, len(sc) + 1)
    # average ties
    _, inv, cnt = np.unique(sc, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, ranks); ranks = (sums / cnt)[inv]
    n1 = lab.sum(); n0 = len(lab) - n1
    return float((ranks[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def trace(dry):
    J.mkdir(parents=True, exist_ok=True)
    L.set_determinism(); torch.set_num_threads(2)
    rows, vids_all = [], []
    for sig in SIGNALS:
        keys, kinds, methods, splits, Xraw = fps25_arrays(sig)
        te = splits == "test"
        k, kd, md, Xr = keys[te], kinds[te], methods[te], Xraw[te]
        fs = 25.0
        fake_frac = float(np.mean([N.band_fraction(x, fs, 4, 12) for x in Xr[kd == "fake"]]))
        real_frac = float(np.mean([N.band_fraction(x, fs, 4, 12) for x in Xr[kd == "real"]]))
        conds = [("none", None)] + [(f"real_noise_{int(l * 100)}pct", l) for l in (0.25, 0.5, 0.75, 1.0)] + \
                [(f"fake_lowpass_{fc}Hz", fc) for fc in (4, 6, 8)]
        variants = {}
        for cname, par in conds:
            X2 = Xr.copy()
            if cname.startswith("real_noise"):
                rng = np.random.RandomState(2027)
                for i in np.where(kd == "real")[0]:
                    X2[i] = N.add_band_noise(Xr[i], fs, 4, 12, par * fake_frac, rng)
            elif cname.startswith("fake_lowpass"):
                for i in np.where(kd == "fake")[0]:
                    X2[i] = N.lowpass(Xr[i], fs, par)
            variants[cname] = np.stack([N.zs(x) for x in X2])
            ach = float(np.mean([N.band_fraction(x, fs, 4, 12) for x in X2[kd == "real"]]))
            rows.append(dict(signal=sig, condition=cname, level=par, real_4_12_frac_after=ach,
                             real_4_12_frac_before=real_frac, fake_4_12_frac=fake_frac))
        for sd in seeds(dry):
            m = load_resnet(f"D7_fps25_{sig}_s{sd}" + ("_dry" if dry else ""))
            base = N.video_table(k, kd, md, N.predict_resnet(m, variants["none"]))
            thr = N.eer_threshold(base.label, base.prob)
            for cname, Xv in variants.items():
                v = N.video_table(k, kd, md, N.predict_resnet(m, Xv))
                v = v.assign(signal=sig, seed=sd, condition=cname, thr=thr)
                vids_all.append(v)
    V = pd.concat(vids_all, ignore_index=True)
    L.write_csv_atomic(J / f"j1a_video_preds{'_dry' if dry else ''}.csv", V)
    res = []
    for (sig, cname), g in V.groupby(["signal", "condition"]):
        per_seed = []
        for sd, gs in g.groupby("seed"):
            per_seed.append(dict(auc=fast_auc(gs.label, gs.prob),
                                 real_as_fake=float((gs[gs.label == 0].prob >= gs.thr.iloc[0]).mean()),
                                 fake_as_real=float((gs[gs.label == 1].prob < gs.thr.iloc[0]).mean())))
        ps = pd.DataFrame(per_seed)
        # bootstrap CI of the seed-mean AUC (resample videos, stratified by class)
        piv = g.pivot_table(index=["key", "label"], columns="seed", values="prob").reset_index()
        lab = piv.label.values; P_ = piv.drop(columns=["key", "label"]).values
        rs = np.random.RandomState(2027); bs = []
        i0, i1 = np.where(lab == 0)[0], np.where(lab == 1)[0]
        for _ in range(200 if dry else 1000):
            ix = np.concatenate([rs.choice(i0, len(i0)), rs.choice(i1, len(i1))])
            bs.append(np.mean([fast_auc(lab[ix], P_[ix, j]) for j in range(P_.shape[1])]))
        res.append(dict(signal=sig, condition=cname, auc_mean=ps.auc.mean(), auc_seed_std=ps.auc.std(ddof=0),
                        ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                        real_as_fake=ps.real_as_fake.mean(), fake_as_real=ps.fake_as_real.mean(), n_videos=len(piv)))
    out = pd.DataFrame(res).merge(pd.DataFrame(rows), on=["signal", "condition"], how="left")
    L.write_csv_atomic(J / f"j1a_results{'_dry' if dry else ''}.csv", out)
    print(out.round(3).to_string(index=False))


# ── J1b video-level ───────────────────────────────────────────────────────────

def jitter_sigma():
    """Per-channel σ of an independent per-frame offset that raises the reals' mean |Δ frame mean| to the fakes' level
    (Gaussian approximation; full frame, fps25 frames from D2)."""
    ch = {"real": [], "fake": []}
    for f in sorted((L.FG / "D" / "frames" / "fps25").glob("*.npz")):
        z = np.load(f)
        if str(z["status"]) != "ok": continue
        ch[str(z["kind"])].append(np.abs(np.diff(z["full"], axis=0)).mean())
    mr, mf = float(np.mean(ch["real"])), float(np.mean(ch["fake"]))
    sr, sf = mr * np.sqrt(np.pi / 2), mf * np.sqrt(np.pi / 2)
    return float(np.sqrt(max(sf ** 2 - sr ** 2, 0) / 2)), mr, mf


def make_sample(dry):
    s = pd.read_csv(C.CX / "c2b_sample.csv")
    s = s[(s.method != "EchoMimic") & (s.split == "test")]
    rs = np.random.RandomState(2027)
    reals = s[s.kind == "real"]
    reals = reals.iloc[np.sort(rs.choice(len(reals), size=min(100, len(reals)), replace=False))]
    fk = s[s.kind == "fake"]; per = {m: g for m, g in fk.groupby("method")}
    n_m = {m: 100 // len(per) + (1 if i < 100 % len(per) else 0) for i, m in enumerate(sorted(per))}
    fakes = pd.concat([g.iloc[np.sort(rs.choice(len(g), size=min(n_m[m], len(g)), replace=False))] for m, g in per.items()])
    out = pd.concat([reals, fakes], ignore_index=True)
    if dry: out = out.groupby("kind").head(3)
    L.write_csv_atomic(J / f"j1b_sample{'_dry' if dry else ''}.csv", out)
    return out


def make(shard, nshards, dry):
    J.mkdir(parents=True, exist_ok=True)
    smp = J / f"j1b_sample{'_dry' if dry else ''}.csv"
    s = pd.read_csv(smp) if smp.exists() else make_sample(dry)
    sigma, mr, mf = jitter_sigma()
    if shard == 0:
        L.write_json_atomic(J / f"j1b_jitter_calibration{'_dry' if dry else ''}.json",
                            dict(sigma_per_channel=sigma, real_mean_abs_diff=mr, fake_mean_abs_diff=mf,
                                 source="results/fg2027/D/frames/fps25 (full-frame per-frame means)"))
    for r in s.iloc[shard::nshards].itertuples():
        src = str(C.NORM_DIR / "fps25" / r.relpath)
        for variant in ("j1b_ctl", "j1b_mod"):
            out = C.NORM_DIR / variant / r.relpath
            if out.exists(): continue
            out.parent.mkdir(parents=True, exist_ok=True)
            frames, fps = C.read_frames(src)
            F = np.stack(frames).astype(np.float32)
            if variant == "j1b_mod":
                rng = np.random.RandomState(zlib.crc32(r.key.encode()) & 0x7FFFFFFF)
                if r.kind == "real":
                    off = rng.normal(0, sigma, size=(len(F), 1, 1, 3)).astype(np.float32)
                    F = F + off + rng.uniform(0, 1, size=F.shape).astype(np.float32) - 0.5   # dithered rounding
                else:
                    P_ = np.concatenate([F[:1], F, F[-1:]])
                    F = (P_[:-2] + P_[1:-1] + P_[2:]) / 3.0
            U8 = np.clip(np.rint(F), 0, 255).astype(np.uint8)
            h, w = U8.shape[1:3]
            tmp = out.with_name(out.stem + ".tmp.mp4")
            p = subprocess.Popen([C.ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                  "-s", f"{w}x{h}", "-r", "25", "-i", "-"] + ENC + [str(tmp)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            p.stdin.write(U8.tobytes()); p.stdin.close(); err = p.stderr.read().decode(); p.wait()
            if p.returncode == 0 and tmp.exists():
                os.replace(tmp, out)
            else:
                print(f"FAIL {r.key} {variant}: {err[-200:]}", flush=True)


def video(dry):
    import c_train as T
    import clip
    L.set_determinism(); torch.set_num_threads(2)
    s = pd.read_csv(J / f"j1b_sample{'_dry' if dry else ''}.csv")
    res, vids = [], []
    # traces: original fps25 (existing extraction) and the two new versions
    for variant in ("fps25", "j1b_ctl", "j1b_mod"):
        for sig in VID_SIGNALS:
            rows = []
            for r in s.itertuples():
                f = C.CX / "extract" / variant / f"{r.key}.npz"
                if not f.exists(): continue
                z = np.load(f)
                if str(z["status"]) != "ok": continue
                for i in range(len(z["windows"])):
                    rows.append((r.key, r.kind, r.method, N.zs(z[sig][i].astype(np.float32))))
            if not rows: continue
            keys = np.array([x[0] for x in rows]); kinds = np.array([x[1] for x in rows]); methods = np.array([x[2] for x in rows])
            X = np.stack([x[3] for x in rows])
            for sd in seeds(dry):
                m = load_resnet(f"D7_fps25_{sig}_s{sd}" + ("_dry" if dry else ""))
                v = N.video_table(keys, kinds, methods, N.predict_resnet(m, X)).assign(variant=variant, signal=sig, seed=sd)
                vids.append(v)
    # CLIP
    model, prep = clip.load("ViT-L/14", device="cuda")
    feats = {}
    for variant in ("fps25", "j1b_ctl", "j1b_mod"):
        for r in s.itertuples():
            path = C.NORM_DIR / variant / r.relpath
            if not path.exists(): continue
            ims, st = C.clip_frames(str(path))
            if ims is None: continue
            with torch.no_grad():
                feats[(variant, r.key)] = model.encode_image(torch.stack([prep(im) for im in ims]).cuda()).float().mean(0).cpu().numpy()
    for variant in ("fps25", "j1b_ctl", "j1b_mod"):
        ks = [k for (vv, k) in feats if vv == variant]
        if not ks: continue
        sub = s.set_index("key").loc[ks]
        Xc = np.stack([feats[(variant, k)] for k in ks]).astype(np.float32)
        for sd in seeds(dry):
            m = L.MODELS["clip_only"]().to(L.DEVICE)
            m.load_state_dict(torch.load(N.MODELS_DIR / (f"C4_fps30_clip_only_s{sd}" + ("_dry" if dry else "") + ".pt"), map_location=L.DEVICE))
            a = dict(W=np.zeros((len(Xc), 160), np.float32), D=np.zeros((len(Xc), 64), np.float32), C=Xc,
                     L=np.zeros(len(Xc), np.float32), S=ks)
            p = torch.sigmoid(L.predict(m, a)).cpu().numpy()
            vids.append(N.video_table(np.array(ks), sub.kind.values, sub.method.values, p).assign(variant=variant, signal="clip", seed=sd))
    V = pd.concat(vids, ignore_index=True)
    L.write_csv_atomic(J / f"j1b_video_preds{'_dry' if dry else ''}.csv", V)
    # thresholds = EER of the unmodified fps25 (original file) predictions of the same 200 videos
    for (sig, sd), g in V.groupby(["signal", "seed"]):
        base = g[g.variant == "fps25"]
        thr = N.eer_threshold(base.label, base.prob) if base.label.nunique() == 2 else 0.5
        for variant, gv in g.groupby("variant"):
            res.append(dict(signal=sig, seed=sd, variant=variant, auc=fast_auc(gv.label, gv.prob),
                            real_mean_prob=gv[gv.label == 0].prob.mean(), fake_mean_prob=gv[gv.label == 1].prob.mean(),
                            real_as_fake=float((gv[gv.label == 0].prob >= thr).mean()),
                            fake_as_real=float((gv[gv.label == 1].prob < thr).mean()),
                            n_real=int((gv.label == 0).sum()), n_fake=int((gv.label == 1).sum())))
    R = pd.DataFrame(res)
    summ = R.groupby(["signal", "variant"]).agg(auc=("auc", "mean"), auc_seed_std=("auc", lambda x: x.std(ddof=0)),
                                                real_mean_prob=("real_mean_prob", "mean"), fake_mean_prob=("fake_mean_prob", "mean"),
                                                real_as_fake=("real_as_fake", "mean"), fake_as_real=("fake_as_real", "mean"),
                                                n_real=("n_real", "first"), n_fake=("n_fake", "first")).reset_index()
    # 95% bootstrap CI of the seed-mean pooled AUC (1,000 video resamples stratified by class; same resamples for every row)
    ci = []
    for (sig, variant), g in V.groupby(["signal", "variant"]):
        P_ = g.pivot_table(index="key", columns="seed", values="prob"); lab = g.groupby("key").label.first().loc[P_.index].values
        rs = np.random.RandomState(2027); i0, i1 = np.where(lab == 0)[0], np.where(lab == 1)[0]
        bs = []
        for _ in range(50 if dry else 1000):
            ix = np.concatenate([rs.choice(i0, len(i0)), rs.choice(i1, len(i1))])
            bs.append(np.mean([fast_auc(lab[ix], P_.values[ix, j]) for j in range(P_.shape[1])]))
        ci.append(dict(signal=sig, variant=variant, ci_lo=float(np.nanpercentile(bs, 2.5)), ci_hi=float(np.nanpercentile(bs, 97.5))))
    summ = summ.merge(pd.DataFrame(ci), on=["signal", "variant"])
    L.write_csv_atomic(J / f"j1b_results{'_dry' if dry else ''}.csv", summ)
    print(summ.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    {"models": lambda: models(a.dry), "trace": lambda: trace(a.dry), "sample": lambda: make_sample(a.dry),
     "make": lambda: make(a.shard, a.nshards, a.dry), "video": lambda: video(a.dry)}[a.cmd]()


if __name__ == "__main__":
    main()

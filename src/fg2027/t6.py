#!/usr/bin/env python3
"""
t6.py — T6: Q1 mechanism test with a SECOND generator (Thin-Plate-Spline Motion Model, TPSMM) under matched sampling, plus the
LivePortrait versions of Q1 re-analysed the same way (window 0 only), on the same 200 Celeb-real clips (Q/q1_sample.csv).
  prepare   per clip: face box from the first frames of the 300-frame driving clip (c_lib.detect_bbox: BlazeFace, square 1.5x box);
            256x256 crop of every frame → T/q2/inputs/<key>_crop.mp4 (CRF 10) and frame-0 crop → <key>_src.png (TPSMM inputs)
  [t6_tps_generate.py in the TPSMM environment → T/q2/gen/b_tps/<key>.mp4: mode (b), the generated crop, no paste-back]
  paste     mode (a): the generated crop resized to the box and pasted (8-px feathered mask) into the clip's FROZEN first frame (as
            LivePortrait mode a: body / background = first frame) → T/q2/gen/a_tps/<key>.mp4
  common    the Q1 common pipeline (q1_common: resize — full-frame set 640x360, crop set 512x512 — libx264 medium CRF 23 GOP 30
            yuv420p at the clip fps): a_tps (full-frame set, real = Q/common/real_full), real_crop_tps and b_tps (crop set)
  extract   window 0 (frames 0–159) of every version — real_full, a, a2, real_crop, b (Q/common) and a_tps, real_crop_tps, b_tps
            (T/q2/common): r_extract.extract (face box / C3a background / full-frame means) + RhythmFormer window 0 → T/q2/extract
  train     analysis 1: 1D ResNet real vs own reenactment, one window per video; pairs lp_a, lp_a2, lp_b (LivePortrait, Q1) and
            tps_a, tps_b (TPSMM); signals face CHROM, face green, bg CHROM, full-frame CHROM, RhythmFormer; plain / shuffled / bands;
            identity split of the sample; 5 seeds → C/raw/T6/self_<pair>/resnet1d_<sig>_<cond>/s<seed>.*
  power     analysis 2: window-0 band-power fractions (low < 0.7, cardiac 0.7–4, high 4–12 Hz) per version, face and bg CHROM,
            mean with 1,000-resample CI → T/t6_band_power.csv
  clip      window-0 CLIP of every version (s_clip.frames_w0) → T/q2/clip/<version>/<key>.npy
  detect    analysis 3: matched detectors (S2 design: families tf / cdf; face CHROM, bg CHROM, face green ResNets and window-0
            clip_only; 5 seeds) score every version (window 0); fraction called fake at each model's own-test EER → T/t6_detectors.csv
"""

import argparse
import subprocess
import sys
import zlib

sys.dont_write_bytecode = True
import cv2
import numpy as np
import pandas as pd

import c_lib as C
import c_train as T
import fglib as L

TD = L.FG / "T"; Q2 = TD / "q2"; Q = L.FG / "Q"
ENC = ["-c:v", "libx264", "-preset", "medium", "-crf", "23", "-g", "30", "-pix_fmt", "yuv420p", "-an"]
SIZE = {"a_tps": (640, 360), "real_crop_tps": (512, 512), "b_tps": (512, 512)}
VERS = {"real_full": Q / "common", "a": Q / "common", "a2": Q / "common", "real_crop": Q / "common", "b": Q / "common",
        "a_tps": Q2 / "common", "real_crop_tps": Q2 / "common", "b_tps": Q2 / "common"}
PAIRS = {"lp_a": ("real_full", "a"), "lp_a2": ("real_full", "a2"), "lp_b": ("real_crop", "b"), "tps_a": ("real_full", "a_tps"), "tps_b": ("real_crop_tps", "b_tps")}
SIGS = ("chrom", "green", "bg_chrom", "ff_chrom", "rppg")
CONDS = ("plain", "shuf", "bandlow", "bandcard", "bandhigh12")


def sample(dry=False):
    s = pd.read_csv(Q / "q1_sample.csv")
    return s.groupby("split").head(4) if dry else s


def writer(path, w, h, fps, crf="10"):
    return subprocess.Popen([C.ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
                             "-c:v", "libx264", "-crf", crf, "-pix_fmt", "yuv420p", "-an", str(path)], stdin=subprocess.PIPE)


def frames_of(path, n=300):
    cap = cv2.VideoCapture(str(path)); fr = []
    while len(fr) < n:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    cap.release(); return fr


def cmd_prepare(a):
    (Q2 / "inputs").mkdir(parents=True, exist_ok=True); boxes = []
    for r in sample(a.dry).itertuples():
        o = Q2 / "inputs" / f"{r.key}_crop.mp4"
        fr = frames_of(Q / "inputs" / f"{r.key}_drv.mp4")
        if len(fr) < 160: continue
        b = C.detect_bbox([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in fr[:30]])
        if b is None: continue
        x1, y1, x2, y2 = b; boxes.append(dict(key=r.key, x1=x1, y1=y1, x2=x2, y2=y2, h=fr[0].shape[0], w=fr[0].shape[1]))
        if o.exists(): continue
        crops = [cv2.resize(f[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_AREA) for f in fr]
        cv2.imwrite(str(Q2 / "inputs" / f"{r.key}_src.png"), crops[0])
        tmp = o.with_name(o.name + ".tmp.mp4"); p = writer(tmp, 256, 256, r.fps)
        for c in crops: p.stdin.write(np.ascontiguousarray(c).tobytes())
        p.stdin.close(); p.wait(); tmp.replace(o)
    L.write_csv_atomic(Q2 / f"boxes{'_dry' if a.dry else ''}.csv", pd.DataFrame(boxes)); print("prepared", len(boxes))


def cmd_paste(a):
    bx = pd.read_csv(Q2 / f"boxes{'_dry' if a.dry else ''}.csv").set_index("key"); od = Q2 / "gen" / "a_tps"; od.mkdir(parents=True, exist_ok=True)
    for r in sample(a.dry).itertuples():
        g = Q2 / "gen" / "b_tps" / f"{r.key}.mp4"; o = od / f"{r.key}.mp4"
        if o.exists() or not g.exists() or r.key not in bx.index: continue
        b = bx.loc[r.key]; x1, y1, x2, y2 = int(b.x1), int(b.y1), int(b.x2), int(b.y2)
        first = frames_of(Q / "inputs" / f"{r.key}_drv.mp4", 1)[0]; H, W = first.shape[:2]
        m = np.zeros((y2 - y1, x2 - x1), np.float32); m[8:-8, 8:-8] = 1; m = cv2.GaussianBlur(m, (0, 0), 4)[..., None]
        tmp = o.with_name(o.name + ".tmp.mp4"); p = writer(tmp, W, H, r.fps)
        for f in frames_of(g):
            out = first.copy().astype(np.float32); patch = cv2.resize(f, (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC).astype(np.float32)
            out[y1:y2, x1:x2] = m * patch + (1 - m) * out[y1:y2, x1:x2]
            p.stdin.write(np.ascontiguousarray(np.clip(out, 0, 255).astype(np.uint8)).tobytes())
        p.stdin.close(); p.wait(); tmp.replace(o)
    print("paste done")


def cmd_common(a):
    src = {"a_tps": lambda k: Q2 / "gen" / "a_tps" / f"{k}.mp4", "real_crop_tps": lambda k: Q2 / "inputs" / f"{k}_crop.mp4",
           "b_tps": lambda k: Q2 / "gen" / "b_tps" / f"{k}.mp4"}
    for v, fn in src.items():
        w, h = SIZE[v]
        for r in sample(a.dry).itertuples():
            out = Q2 / "common" / v / f"{r.key}.mp4"; sp = fn(r.key)
            if out.exists() or not sp.exists(): continue
            out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_name(out.name + ".tmp.mp4")
            p = subprocess.Popen([C.ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{r.fps}",
                                  "-i", "-"] + ENC + ["-r", f"{r.fps}", str(tmp)], stdin=subprocess.PIPE)
            for f in frames_of(sp): p.stdin.write(np.ascontiguousarray(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)).tobytes())
            p.stdin.close(); p.wait()
            if p.returncode == 0: tmp.replace(out)
    print("common done")


def cmd_extract(a):
    import torch
    import r_extract as RX
    L.set_determinism(); torch.set_num_threads(2)
    jobs = [(v, r.key) for v in VERS for r in sample(a.dry).itertuples()][a.shard::a.nshards]
    for v, k in jobs:
        o = Q2 / "extract" / v / f"{k}.npz"; p = VERS[v] / v / f"{k}.mp4"
        if o.exists() or not p.exists(): continue
        o.parent.mkdir(parents=True, exist_ok=True)
        try:
            d = RX.extract(str(p), 160)
            if d["status"] == "ok":
                if int(d["n_read"]) < 160: d["status"] = "too_short"
                else:
                    fr, _ = C.read_frames(str(p), max_frames=160)
                    try: d["rppg"] = C.rf_waveform(fr[:160], "cuda")[0]
                    except ValueError: d["rppg"] = np.zeros(0, np.float32)
        except Exception as e:
            d = dict(status=f"error:{type(e).__name__}", n_read=0, fps=0.0)
        d.update(key=k, version=v)
        tmp = o.with_name(o.name + ".tmp.npz"); np.savez(tmp, **{x: np.asarray(y) for x, y in d.items()}); tmp.replace(o)
    print("extract done", a.shard)


def trace(z, sig, cond, key):
    import r_lib as R
    fs = float(z["fps"])
    if sig == "rppg":
        if "rppg" not in z.files or z["rppg"].size == 0: return None
        x = z["rppg"].astype(np.float32)
    else:
        x = R.trace(z, sig, fs, 160)
    if cond == "shuf": x = x[C.shuffle_perm(key, 0)]
    elif cond.startswith("band"): x = T.band(np.asarray(x, np.float32), fs, cond)
    return T.zscore(np.asarray(x, np.float32))


def load_version(v, sig, cond):
    out = {}
    for p in sorted((Q2 / "extract" / v).glob("*.npz")):
        z = np.load(p)
        if str(z["status"]) != "ok": continue
        x = trace(z, sig, cond, str(z["key"]))
        if x is not None: out[str(z["key"])] = x
    return out


def cmd_train(a):
    import json
    import torch
    import night_lib as N
    spec = json.loads(a.spec); torch.set_num_threads(2); L.set_determinism()
    pair, sig, cond, sd = spec["pair"], spec["signal"], spec["cond"], spec["seed"]
    rv, fv = PAIRS[pair]; R_, F_ = load_version(rv, sig, cond), load_version(fv, sig, cond)
    keys = sorted(set(R_) & set(F_))                             # a clip and its reenactment always together (same split)
    sp = dict(zip(sample().key, sample().split))
    K = np.array(keys + keys); y = np.r_[np.zeros(len(keys)), np.ones(len(keys))].astype(np.float32)
    X = np.stack([R_[k] for k in keys] + [F_[k] for k in keys]).astype(np.float32); S = np.array([sp[k] for k in K])
    uk = np.array([f"{k}#{int(l)}" for k, l in zip(K, y)])
    tr, te = S == "train", S == "test"
    m = N.train_resnet(X[tr], y[tr], sd, epochs=1 if a.dry else 30)
    v = N.video_table(uk[te], np.where(y[te] == 1, "fake", "real"), np.where(y[te] == 1, pair, "real"), N.predict_resnet(m, X[te]))
    extra = dict(pair=pair, real_version=rv, fake_version=fv, signal=sig, cond=cond, n_clips=len(keys), n_train_clips=int(tr.sum() // 2),
                 sampling="one window per video (frames 0-159) for real and reenacted clips", classifier="PulseGuard 1D ResNet, fixed 30 epochs")
    aucs = N.write_run("T6", f"self_{pair}", f"resnet1d_{sig}_{cond}", sd, v, extra=extra, category="self", dry=a.dry)
    print("OK", spec, aucs)


def cmd_power(a):
    out = []
    for v in VERS:
        for sig in ("chrom", "bg_chrom"):
            fr = []
            for p in sorted((Q2 / "extract" / v).glob("*.npz")):
                z = np.load(p)
                if str(z["status"]) != "ok": continue
                import r_lib as R
                x = R.trace(z, sig, float(z["fps"]), 160).astype(np.float64); fs = float(z["fps"])
                P_ = np.abs(np.fft.rfft(x - x.mean())) ** 2; f = np.fft.rfftfreq(len(x), 1 / fs); P_[0] = 0; tot = max(P_.sum(), 1e-20)
                fr.append([P_[(f > 0) & (f < 0.7)].sum() / tot, P_[(f >= 0.7) & (f < 4)].sum() / tot, P_[(f >= 4) & (f <= 12)].sum() / tot])
            if not fr: continue
            fr = np.array(fr); rs = np.random.RandomState(2027); bs = np.array([fr[rs.randint(0, len(fr), len(fr))].mean(0) for _ in range(100 if a.dry else 1000)])
            for j, band in enumerate(("low", "cardiac", "high_4_12")):
                out.append(dict(version=v, signal=sig, band=band, mean_fraction=fr[:, j].mean(), ci_lo=np.percentile(bs[:, j], 2.5), ci_hi=np.percentile(bs[:, j], 97.5), n=len(fr)))
    d = pd.DataFrame(out); L.write_csv_atomic(TD / f"t6_band_power{'_dry' if a.dry else ''}.csv", d); print(d.round(3).to_string(index=False))


def cmd_clip(a):
    import clip
    import torch
    import s_clip
    torch.set_num_threads(2); model, prep = clip.load("ViT-L/14", device="cuda")
    for v, k in [(v, r.key) for v in VERS for r in sample(a.dry).itertuples()][a.shard::a.nshards]:
        o = Q2 / "clip" / v / f"{k}.npy"; p = VERS[v] / v / f"{k}.mp4"
        if o.exists() or not p.exists(): continue
        ims, _ = s_clip.frames_w0(str(p))
        if len(ims) < 10: continue
        o.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad(): f = model.encode_image(torch.stack([prep(i) for i in ims]).cuda()).float().mean(0).cpu().numpy()
        tmp = o.with_name(o.name + ".tmp.npy"); np.save(tmp, f.astype(np.float32)); tmp.replace(o)
    print("clip done", a.shard)


def cmd_detect(a):
    """S2-design matched detectors; one process per (family, model, seed) spec; writes T/q2/detect/<fam>_<model>_s<seed>.csv."""
    import json
    import torch
    import night_lib as N
    import s2
    spec = json.loads(a.spec); torch.set_num_threads(2); L.set_determinism()
    fam, mdl, sd = spec["family"], spec["model"], spec["seed"]; sig = "chrom" if mdl == "clip_only" else mdl
    src = s2.family_rows(fam, sig)
    k = np.array([r[0] for r in src]); kd = np.array([r[1] for r in src]); me = np.array([r[2] for r in src]); sp = np.array([r[3] for r in src])
    y = (kd == "fake").astype(np.float32); tr, va, te = sp == "train", sp == "val", sp == "test"
    if mdl == "clip_only":
        X = np.stack([np.load(s2.CL / r[5] / f"{r[0]}.npy").astype(np.float32).reshape(-1) for r in src])
        z160, z64 = np.zeros((len(X), 160), np.float32), np.zeros((len(X), 64), np.float32)
        mk = lambda m: dict(W=z160[m], D=z64[m], C=X[m], L=y[m], S=k[m].tolist())
        L.seed_all(sd); model = L.MODELS["clip_only"]().to(L.DEVICE); model, _ = L.train_early_stop(model, mk(tr), mk(va), sd, n_epochs=1 if a.dry else 30)
        def pred(XX):
            d_ = dict(W=np.zeros((len(XX), 160), np.float32), D=np.zeros((len(XX), 64), np.float32), C=XX, L=np.zeros(len(XX), np.float32), S=[str(i) for i in range(len(XX))])
            return torch.sigmoid(L.predict(model, d_)).cpu().numpy()
    else:
        X = np.stack([r[4] for r in src]).astype(np.float32); model = N.train_resnet(X[tr], y[tr], sd, epochs=1 if a.dry else 30)
        pred = lambda XX: N.predict_resnet(model, XX)
    own = N.video_table(k[te], kd[te], me[te], pred(X[te])); thr = N.eer_threshold(own.label.values, own.prob.values)
    rows = []
    for v in VERS:
        if mdl == "clip_only":
            ks = sorted(p.stem for p in (Q2 / "clip" / v).glob("*.npy"))
            if not ks: continue
            XX = np.stack([np.load(Q2 / "clip" / v / f"{x}.npy") for x in ks]).astype(np.float32)
        else:
            dd = load_version(v, sig, "plain"); ks = sorted(dd)
            if not ks: continue
            XX = np.stack([dd[x] for x in ks]).astype(np.float32)
        rows.append(pd.DataFrame(dict(key=ks, version=v, prob=pred(XX), thr=thr)))
    d = pd.concat(rows, ignore_index=True); (Q2 / "detect").mkdir(parents=True, exist_ok=True)
    L.write_csv_atomic(Q2 / "detect" / f"{fam}_{mdl}_s{sd}{'_dry' if a.dry else ''}.csv", d); print("OK", spec)


def cmd_detect_summary(a):
    rows = []
    for f in sorted((Q2 / "detect").glob("*_s*.csv")):
        if f.name.endswith("_dry.csv") != a.dry: continue
        fam, rest = f.stem.removesuffix("_dry").split("_", 1); mdl, sd = rest.rsplit("_s", 1); d = pd.read_csv(f)
        for v, g in d.groupby("version"): rows.append(dict(family=fam, model=mdl, seed=int(sd), version=v, frac_fake=float((g.prob >= g.thr).mean()), n=len(g)))
    D = pd.DataFrame(rows)
    S = D.groupby(["family", "model", "version"]).agg(frac_fake=("frac_fake", "mean"), sd=("frac_fake", lambda x: x.std(ddof=0)), n=("n", "first"), n_seeds=("seed", "nunique")).reset_index()
    L.write_csv_atomic(TD / f"t6_detectors{'_dry' if a.dry else ''}.csv", S); print(S.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--spec"); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); TD.mkdir(parents=True, exist_ok=True)
    {"prepare": cmd_prepare, "paste": cmd_paste, "common": cmd_common, "extract": cmd_extract, "train": cmd_train, "power": cmd_power,
     "clip": cmd_clip, "detect": cmd_detect, "detect_summary": cmd_detect_summary}[a.cmd](a)


if __name__ == "__main__":
    import os
    main(); sys.stdout.flush(); sys.stderr.flush(); os._exit(0)

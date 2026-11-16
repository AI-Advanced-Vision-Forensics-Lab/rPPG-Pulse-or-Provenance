#!/usr/bin/env python3
"""
t3_p3.py — T3: p3_standalone.py under MATCHED temporal sampling (still imports NO project code). Identical to p3_standalone.py
except evaluate: ONLY window 0 (frames 0–159) of every video, for reals and fakes alike, and videos with fewer than 160 frames are
excluded (so no window is stretched and every variant uses the same videos). Reuses the p3_standalone extraction (read-only);
results → --res CSV.

Original description (p3_standalone.py):

Input : the TF C2 sample list (CSV with columns key, kind, method, path, identity) and the MediaPipe BlazeFace model file.
Steps : (1) per video, decode with OpenCV; fakes: first 160 frames; reals: windows of 160 frames every 60 frames.
            Videos shorter than 160 frames are linearly resampled to 160 samples (marked "stretched").
        (2) face box: first BlazeFace detection (confidence ≥ 0.5) in the first 30 frames, square side 1.5 × max(w, h),
            one box per video. Background patch: a square of the same size in the frame corner farthest from the face,
            if it does not overlap the face box; otherwise the mean of everything outside the face box.
        (3) per window: mean RGB inside the box per frame → CHROM (X = 3R − 2G, Y = 1.5R + G − 1.5B, S = X − (σX/σY)·Y),
            z-scored; same for the background patch; shuffled = frames permuted (seeded by key and window).
        (4) features: relative power spectrum of the z-scored trace (rFFT, DC removed, normalised to sum 1), interpolated
            onto a fixed grid 0.2–12.0 Hz in 0.1 Hz steps using each video's own fps; band variants keep only 0.7–4 Hz or
            4–12 Hz grid points and use only unstretched windows.
        (5) classifier: StandardScaler + logistic regression (L2, C = 1, lbfgs, max_iter 5000); train on the training
            identities, test on the test identities (TEST/VAL identity lists hard-coded below; validation identities unused).
            Video score = mean window probability; AUC per method (method fakes vs all test reals), overall = mean;
            95% bootstrap CI (1,000 video resamples stratified by method and class, reals shared).
Usage : p3_standalone.py extract --csv C --model M --out DIR [--shard i --nshards n] [--dry]
        p3_standalone.py evaluate --csv C --out DIR [--dry]
"""

import argparse
import os
import sys
import zlib

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

TEST_IDS = {"id0", "id4", "id6", "id11", "id13", "id16", "id23", "id27", "id54"}
VAL_IDS = {"id8", "id12", "id19", "id22", "id34", "id42", "id44", "id52", "id56"}
WIN, STRIDE, MINF = 160, 60, 60
GRID = np.round(np.arange(0.2, 12.0001, 0.1), 2)


def split_of(identity):
    return "test" if identity in TEST_IDS else "val" if identity in VAL_IDS else "train"


def read(path, max_frames=None):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS); fr = []
    while max_frames is None or len(fr) < max_frames:
        ok, f = cap.read()
        if not ok: break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return fr, fps


def face_box(frames, det):
    import mediapipe as mp
    for f in frames[:30]:
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f)))
        if not r.detections: continue
        d = max(r.detections, key=lambda x: x.categories[0].score).bounding_box
        h, w = f.shape[:2]; cx, cy = d.origin_x + d.width / 2, d.origin_y + d.height / 2; s = max(d.width, d.height) * 1.5
        return int(max(0, cx - s / 2)), int(max(0, cy - s / 2)), int(min(w, cx + s / 2)), int(min(h, cy + s / 2))
    return None


def corner_patch(box, h, w):
    x1, y1, x2, y2 = box; sw, sh = x2 - x1, y2 - y1; fx, fy = (x1 + x2) / 2, (y1 + y2) / 2; best = None
    for px, py in ((0, 0), (w - sw, 0), (0, h - sh), (w - sw, h - sh)):
        if px < 0 or py < 0: continue
        if not (px + sw <= x1 or px >= x2 or py + sh <= y1 or py >= y2): continue
        dd = (px + sw / 2 - fx) ** 2 + (py + sh / 2 - fy) ** 2
        if best is None or dd > best[0]: best = (dd, (px, py, px + sw, py + sh))
    return None if best is None else best[1]


def chrom(rgb):
    X = 3 * rgb[:, 0] - 2 * rgb[:, 1]; Y = 1.5 * rgb[:, 0] + rgb[:, 1] - 1.5 * rgb[:, 2]
    s = X - (X.std() + 1e-8) / (Y.std() + 1e-8) * Y
    return ((s - s.mean()) / (s.std() + 1e-8)).astype(np.float32)


def means(frames, b):
    x1, y1, x2, y2 = b
    return np.array([cv2.mean(f[y1:y2, x1:x2])[:3] for f in frames], np.float64)


def outside_means(frames, b):
    x1, y1, x2, y2 = b; out = []
    for f in frames:
        tot = np.array(cv2.sumElems(f)[:3]); inn = np.array(cv2.sumElems(f[y1:y2, x1:x2])[:3])
        out.append((tot - inn) / max(f.shape[0] * f.shape[1] - (y2 - y1) * (x2 - x1), 1))
    return np.array(out, np.float64)


def cmd_extract(a):
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision as mpv
    det = mpv.FaceDetector.create_from_options(mpv.FaceDetectorOptions(base_options=mpp.BaseOptions(model_asset_path=a.model), min_detection_confidence=0.5))
    s = pd.read_csv(a.csv)
    if a.dry: s = s.assign(sp=s.identity.map(split_of)).groupby(["method", "sp"]).head(2)
    s = s.iloc[a.shard::a.nshards]
    os.makedirs(a.out, exist_ok=True)
    for r in s.itertuples():
        o = os.path.join(a.out, f"{r.key}.npz")
        if os.path.exists(o): continue
        fr, fps = read(r.path, WIN if r.kind == "fake" else None)
        n = len(fr); res = dict(face=[], bg=[], shuf=[], windows=[])
        if n >= MINF:
            box = face_box(fr, det)
            if box is not None:
                h, w = fr[0].shape[:2]; bp = corner_patch(box, h, w)
                starts = [0] if r.kind == "fake" else list(range(0, max(1, n - WIN + 1), STRIDE))
                for k, st in enumerate(starts):
                    win = fr[st:st + WIN]
                    if len(win) < MINF: continue
                    if len(win) < WIN: win = [win[i] for i in np.linspace(0, len(win) - 1, WIN).round().astype(int)]
                    f = chrom(means(win, box))
                    res["face"].append(f); res["windows"].append(k)
                    res["bg"].append(chrom(means(win, bp)) if bp is not None else chrom(outside_means(win, box)))
                    perm = np.random.RandomState(zlib.crc32(f"{r.key}|{k}".encode()) & 0x7FFFFFFF).permutation(WIN)
                    res["shuf"].append(f[perm])
        np.savez(o + ".tmp.npz", key=r.key, kind=r.kind, method=r.method, identity=r.identity, fps=np.float32(fps), n=np.int32(n),
                 windows=np.array(res["windows"], np.int32), face=np.array(res["face"], np.float32).reshape(-1, WIN),
                 bg=np.array(res["bg"], np.float32).reshape(-1, WIN), shuf=np.array(res["shuf"], np.float32).reshape(-1, WIN))
        os.replace(o + ".tmp.npz", o)
    print("extract done", a.shard)


def spectrum(x, fs):
    p = np.abs(np.fft.rfft(x - x.mean())) ** 2; p[0] = 0; p = p / max(p.sum(), 1e-20)
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    return np.interp(GRID, f, p, right=0.0)


def per_method_auc(v):
    reals = v[v.label == 0]; out = {}
    for m in sorted(set(v[v.label == 1].method)):
        t = pd.concat([v[v.method == m], reals]); out[m] = roc_auc_score(t.label, t.score)
    return out


def boot(v, B):
    rs = np.random.RandomState(2027); groups = v.groupby(["method", "label"]).indices; bs = []
    for _ in range(B):
        ix = np.concatenate([rs.choice(g, len(g)) for g in groups.values()])
        bs.append(np.mean(list(per_method_auc(v.iloc[ix].reset_index(drop=True)).values())))
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def cmd_evaluate(a):
    rows = []
    for fn in sorted(os.listdir(a.out)):
        if not fn.endswith(".npz") or ".tmp" in fn: continue
        z = np.load(os.path.join(a.out, fn))
        if len(z["windows"]) == 0: continue
        fs = float(z["fps"]); st = int(z["n"]) < WIN
        if st: continue                                              # matched: videos < 160 frames excluded
        for i in range(len(z["windows"])):
            if int(z["windows"][i]) != 0: continue                  # matched: window 0 only, reals and fakes
            rows.append(dict(key=str(z["key"]), kind=str(z["kind"]), method=str(z["method"]), split=split_of(str(z["identity"])), stretched=st,
                             face=spectrum(z["face"][i], fs), bg=spectrum(z["bg"][i], fs) if not np.isnan(z["bg"][i]).any() else None,
                             shuf=spectrum(z["shuf"][i], fs)))
    d = pd.DataFrame(rows)
    card = (GRID >= 0.7) & (GRID < 4.0); high = (GRID >= 4.0) & (GRID <= 12.0)
    variants = {"(i) face CHROM, full spectrum": ("face", None, False), "(ii) background patch CHROM": ("bg", None, False),
                "(iii) face CHROM, frames shuffled": ("shuf", None, False), "(iv) face CHROM, 0.7-4 Hz only (unstretched)": ("face", card, True),
                "(iv) face CHROM, 4-12 Hz only (unstretched)": ("face", high, True)}
    out = []
    for name, (col, mask, unst) in variants.items():
        x = d[d[col].notna()]
        if unst: x = x[~x.stretched]
        X = np.stack(x[col].values); X = X[:, mask] if mask is not None else X
        y = (x.kind == "fake").values.astype(int); tr, te = (x.split == "train").values, (x.split == "test").values
        sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X[tr]), y[tr])
        p = clf.predict_proba(sc.transform(X[te]))[:, 1]
        v = pd.DataFrame(dict(key=x.key.values[te], method=np.where(y[te] == 1, x.method.values[te], "real"), label=y[te], score=p)) \
            .groupby(["key", "method", "label"], as_index=False).score.mean()
        pm = per_method_auc(v); lo, hi = boot(v, 50 if a.dry else 1000)
        out.append(dict(variant=name, auc=float(np.mean(list(pm.values()))), ci_lo=lo, ci_hi=hi, n_test_fake=int((v.label == 1).sum()),
                        n_test_real=int((v.label == 0).sum()), n_train_windows=int(tr.sum()), per_method={k: round(v_, 4) for k, v_ in pm.items()}))
    o = pd.DataFrame(out)
    o.to_csv(a.res.replace(".csv", "_dry.csv") if a.dry else a.res, index=False)
    print(o.drop(columns=["per_method"]).round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--csv", required=True); ap.add_argument("--model")
    ap.add_argument("--out", required=True); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--res", default="t3_p3_results.csv")
    a = ap.parse_args()
    {"extract": cmd_extract, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()

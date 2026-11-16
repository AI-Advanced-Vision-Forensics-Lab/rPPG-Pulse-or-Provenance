#!/usr/bin/env python3
"""
r10.py — R10: DeepFakesON-Phys (CelebDF-V2 checkpoint) with our face crops in place of the Haar cascade.
The original baseline (<deepfakeson_phys_repo>/run_deepfakeson_phys.py → data/results/deepfakeson_phys_baseline.json, AUC 0.5758) used
onnxruntime, which is no longer installed. Instead of installing it, the ONNX graph (8 op types: Conv, Tanh, AveragePool, Add,
Mul, Reshape, MatMul, Sigmoid) was exported once, read-only, with the `onnx` package of the LivePortrait env to
R/r10_dfphys_weights.npz + R/r10_dfphys_graph.json, and is executed here by a direct PyTorch interpreter (float32, GPU).
Validation: the Haar pipeline is re-run unchanged (functions copied verbatim from the original script) and must reproduce the
stored per-method AUCs / mean scores.
Variants per video (same videos, same frames, same preprocessing, same model; only the crop differs):
  haar   original: Haar cascade on the first frame, box reused, centre-crop fallback
  blaze  BlazeFace (c_lib.detect_bbox: first detection in the first 30 frames, square side = 1.5 × max(w, h)), box reused for all
         frames, centre-crop fallback (counted)
Videos: exactly the original's — data/videos/real and data/videos/fake/<7 TF methods>, first celebrity ID in the 9 test IDs.
Usage: r10.py score --shard i --nshards n [--dry]  →  R/r10_scores/<shard>.csv ;  r10.py report  →  R/r10_results.csv
"""

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import c_lib as C
import fglib as L

RD = L.FG / "R"
import rppg_paths as RP   # release: paths from configs/paths.json
REAL_DIR = L.DATA / "videos" / "real"
FAKE_DIR = L.DATA / "videos" / "fake"
CASCADE = str(RP.DFPHYS / "haarcascade_frontalface_default.xml")
TEST_IDS = {'id0', 'id4', 'id6', 'id11', 'id13', 'id16', 'id23', 'id27', 'id54'}
FAKE_METHODS = ['AniTalker', 'EchoMimic', 'EDTalk', 'FLOAT', 'IP_LAP', 'Real3DPortrait', 'SadTalker']
LL = 36
BATCH = 256


class Net:
    def __init__(self, dev):
        g = json.load(open(RD / "r10_dfphys_graph.json")); z = np.load(RD / "r10_dfphys_weights.npz")
        self.W = {k: torch.from_numpy(z[k].copy()).to(dev) for k in z.files}
        self.nodes, self.inputs, self.output = g["nodes"], g["inputs"], g["output"]

    @torch.no_grad()
    def __call__(self, deep, raw):
        env = dict(self.W); env[self.inputs[0]] = deep; env[self.inputs[1]] = raw
        for n in self.nodes:
            x = [env[i] for i in n["inp"]]; op, a = n["op"], n["attr"]
            if op == "Conv":
                pads = a.get("pads", [0, 0, 0, 0]); assert pads[0] == pads[2] and pads[1] == pads[3] and a.get("group", 1) == 1
                y = F.conv2d(x[0], x[1], x[2] if len(x) > 2 else None, stride=tuple(a.get("strides", [1, 1])), padding=(pads[0], pads[1]),
                             dilation=tuple(a.get("dilations", [1, 1])))
            elif op == "AveragePool":
                assert not a.get("pads") or not any(a["pads"]); y = F.avg_pool2d(x[0], tuple(a["kernel_shape"]), tuple(a["strides"]))
            elif op == "Tanh": y = torch.tanh(x[0])
            elif op == "Sigmoid": y = torch.sigmoid(x[0])
            elif op == "Add": y = x[0] + x[1]
            elif op == "Mul": y = x[0] * x[1]
            elif op == "MatMul": y = x[0] @ x[1]
            elif op == "Reshape": y = x[0].reshape([int(s) for s in x[1].tolist()])
            else: raise ValueError(op)
            env[n["out"][0]] = y
        return env[self.output]


# ── preprocessing: copied verbatim from run_deepfakeson_phys.py (extract_face_frames generalised to a crop function) ──

def read_all(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened(): return None
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fr = []
    while cap.isOpened() and len(fr) < n_frames:
        ret, frame = cap.read()
        if not ret: break
        fr.append(frame)
    cap.release()
    return fr if len(fr) >= 2 and n_frames >= 2 else None


_CASC = None


def haar_box(frames):
    global _CASC
    _CASC = _CASC or cv2.CascadeClassifier(CASCADE)
    faces = _CASC.detectMultiScale(cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY), 1.1, 4)
    return tuple(faces[0]) if len(faces) > 0 else None          # (x, y, w, h)


def blaze_box(frames):
    b = C.detect_bbox([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames[:30]])
    return None if b is None else (b[0], b[1], b[2] - b[0], b[3] - b[1])


def face_stack(frames, face_box):
    n = len(frames)
    C_R = np.zeros((LL, LL, n), dtype=np.float32); C_G = np.zeros((LL, LL, n), dtype=np.float32); C_B = np.zeros((LL, LL, n), dtype=np.float32)
    for ka, frame in enumerate(frames):
        if face_box is not None:
            x, y, w, h = face_box
            crop = frame[y:y + h, x:x + w]
        else:
            fh, fw = frame.shape[:2]
            s = min(fh, fw)
            crop = frame[(fh - s) // 2:(fh - s) // 2 + s, (fw - s) // 2:(fw - s) // 2 + s]
        face = cv2.resize(crop, (LL, LL), interpolation=cv2.INTER_AREA)
        C_R[:, :, ka] = face[:, :, 0]; C_G[:, :, ka] = face[:, :, 1]; C_B[:, :, ka] = face[:, :, 2]
    return C_R, C_G, C_B


def build_input_arrays(C_R, C_G, C_B):
    n = C_R.shape[2]
    D_R = np.zeros((LL, LL, n), dtype=np.float32); D_G = np.zeros((LL, LL, n), dtype=np.float32); D_B = np.zeros((LL, LL, n), dtype=np.float32)
    for k in range(1, n):
        den_R = C_R[:, :, k] + C_R[:, :, k - 1]; den_R[den_R == 0] = 1e-6
        den_G = C_G[:, :, k] + C_G[:, :, k - 1]; den_G[den_G == 0] = 1e-6
        den_B = C_B[:, :, k] + C_B[:, :, k - 1]; den_B[den_B == 0] = 1e-6
        D_R[:, :, k - 1] = (C_R[:, :, k] - C_R[:, :, k - 1]) / den_R
        D_G[:, :, k - 1] = (C_G[:, :, k] - C_G[:, :, k - 1]) / den_G
        D_B[:, :, k - 1] = (C_B[:, :, k] - C_B[:, :, k - 1]) / den_B
    m_R, m_G, m_B = D_R.mean(2), D_G.mean(2), D_B.mean(2)
    s_R, s_G, s_B = D_R.std(2), D_G.std(2), D_B.std(2)
    mC_R, mC_G, mC_B = C_R.mean(2), C_G.mean(2), C_B.mean(2)
    sC_R, sC_G, sC_B = C_R.std(2), C_G.std(2), C_B.std(2)
    n_out = n - 1
    deep = np.zeros((n_out, 3, LL, LL), dtype=np.float32); raw = np.zeros((n_out, 3, LL, LL), dtype=np.float32)
    for k in range(n_out):
        img_d = np.stack([(D_R[:, :, k] - m_R) / (s_R + 0.1), (D_G[:, :, k] - m_G) / (s_G + 0.1), (D_B[:, :, k] - m_B) / (s_B + 0.1)], axis=-1).astype(np.uint8)
        deep[k] = img_d.transpose(2, 0, 1).astype(np.float32)
        img_r = np.stack([(C_R[:, :, k + 1] - mC_R) / (sC_R + 0.1), (C_G[:, :, k + 1] - mC_G) / (sC_G + 0.1), (C_B[:, :, k + 1] - mC_B) / (sC_B + 0.1)], axis=-1).astype(np.uint8)
        raw[k] = img_r.transpose(2, 0, 1).astype(np.float32)
    return deep, raw


def score(net, frames, box, dev):
    deep, raw = build_input_arrays(*face_stack(frames, box))
    if len(deep) == 0: return None
    p = [net(torch.from_numpy(deep[i:i + BATCH]).to(dev), torch.from_numpy(raw[i:i + BATCH]).to(dev)).flatten().cpu().numpy() for i in range(0, len(deep), BATCH)]
    return float(np.mean(np.concatenate(p)))


def videos():
    v = [(p, "real", "real") for p in sorted(REAL_DIR.glob("*.mp4")) if p.stem.split("_")[0] in TEST_IDS]
    for m in FAKE_METHODS:
        v += [(p, "fake", m) for p in sorted((FAKE_DIR / m).glob("*.mp4")) if p.stem.split("_")[0] in TEST_IDS]
    return v


def cmd_score(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"; net = Net(dev); torch.set_num_threads(2)
    js = videos()
    if a.dry: js = js[:6] + [j for j in js if j[1] == "fake"][:6]
    js = js[a.shard::a.nshards]
    od = RD / ("r10_scores_dry" if a.dry else "r10_scores"); od.mkdir(parents=True, exist_ok=True)
    import time; t0 = time.time()
    out = od / f"{a.shard}.csv"; done = set(pd.read_csv(out).video) if out.exists() else set(); rows = []
    for i, (p, kind, m) in enumerate(js):
        if f"{m}/{p.name}" in done: continue
        if time.time() - t0 > a.max_hours * 3600: print("R10 time cap reached; stopping (resumable)"); break
        fr = read_all(p)
        r = dict(video=f"{m}/{p.name}", label=int(kind == "fake"), method=m, n_frames=len(fr) if fr else 0)
        if fr:
            hb, bb = haar_box(fr), blaze_box(fr)
            r.update(score_haar=score(net, fr, hb, dev), score_blaze=score(net, fr, bb, dev), haar_found=hb is not None, blaze_found=bb is not None)
        rows.append(r)
        if len(rows) >= 25 or i == len(js) - 1:
            d = pd.concat([pd.read_csv(out), pd.DataFrame(rows)]) if out.exists() else pd.DataFrame(rows)
            L.write_csv_atomic(out, d); rows = []
    if rows:
        d = pd.concat([pd.read_csv(out), pd.DataFrame(rows)]) if out.exists() else pd.DataFrame(rows); L.write_csv_atomic(out, d)
    print("r10 score done", a.shard)


def cmd_report(a):
    from sklearn.metrics import roc_auc_score
    import r_eval as E
    d = pd.concat([pd.read_csv(f) for f in sorted((RD / ("r10_scores_dry" if a.dry else "r10_scores")).glob("*.csv"))]).dropna(subset=["score_haar"])
    ref = json.load(open(L.DATA / "results" / "deepfakeson_phys_baseline.json"))
    rows = []
    for var in ("haar", "blaze"):
        s = f"score_{var}"; reals = d[d.label == 0]
        for m in FAKE_METHODS + ["overall"]:
            t = d if m == "overall" else pd.concat([d[d.method == m], reals])
            if t.label.nunique() < 2: continue
            g = {m: t.rename(columns={s: "s0"})[["video", "label", "s0"]].rename(columns={"video": "key"})}
            vb = E.video_boot(g, B=200 if a.dry else 1000)
            r = dict(variant=var, method=m, auc=roc_auc_score(t.label, t[s]), n_real=int((t.label == 0).sum()), n_fake=int((t.label == 1).sum()),
                     mean_fake_score=float(t[t.label == 1][s].mean()), ci_lo=vb["video_ci_lo"], ci_hi=vb["video_ci_hi"],
                     detector_found=float(t[f"{var}_found"].mean()))
            if var == "haar":
                o = ref if m == "overall" else ref["per_method"].get(m, {})
                r.update(stored_auc=o.get("overall_auc", o.get("auc_vs_real")), stored_mean_fake_score=o.get("mean_score"))
            rows.append(r)
    n_all = len(videos()); out = pd.DataFrame(rows).assign(videos_scored=len(d), videos_in_original_set=n_all)
    L.write_csv_atomic(RD / f"r10_results{'_dry' if a.dry else ''}.csv", out)
    print(out.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--max-hours", type=float, default=2.75); a = ap.parse_args()
    {"score": cmd_score, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    import os
    main(); sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)          # skip MediaPipe's interpreter-shutdown handler (raises a TypeError at exit)

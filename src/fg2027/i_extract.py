#!/usr/bin/env python3
"""
i_extract.py — lip / background DCT features for I1–I5 (copied from extract_dct_celebdf.py where it exists).

Per video and window (window plan as in C: fakes window 0; reals stride 60):
  lip   (64)  top-left 8×8 zigzag of the orthonormal 2-D DCT of the 64×64 grayscale lip crop
              (MediaPipe FaceLandmarker IMAGE mode, num_faces=1, landmarks 61/291/0/17, 20 px padding, INTER_AREA) on ONE
              frame per window, as in the original pipeline: fakes the middle frame of the video (n//2), real windows frame
              start+80 (clipped to n-1)
  bg    (64)  same DCT on a 64×64 grayscale background patch, same frame: C3a background region (BlazeFace box, one per
              video): the corner patch when available, otherwise ('outside_box') the largest of the four strips around the
              1.5× face box
  lipT  (160×64, float16)  lip DCT on EVERY frame of the window (I4/I5); lip landmarks every 4th frame with the box
              linearly interpolated in between; only for --temporal sets; reals capped at their first 3 windows with landmarks
Sets: native fps30 fps25 res_norm res25 (C2 sample; fps25/res25 without EchoMimic), f_native (F2), g_native (G).
Output: results/fg2027/I/extract/<set>/<key>.npz   Usage: i_extract.py --set S [--temporal] --shard i --nshards n [--dry]
"""

import argparse
import os
import sys
import time
import traceback

sys.dont_write_bytecode = True
import cv2
import numpy as np
import pandas as pd
from scipy.fft import dctn

import c_lib as C
import fglib as L

I = L.FG / "I"
LIP = [61, 291, 0, 17]
PAD, PATCH, BLOCK, MAX_REAL_WINDOWS_T, LM_STEP = 20, 64, 8, 3, 4


def _zigzag(n=8):
    out = []
    for d in range(2 * n - 1):
        if d % 2 == 0:
            r, c = min(d, n - 1), max(0, d - n + 1)
            while r >= 0 and c < n: out.append((r, c)); r -= 1; c += 1
        else:
            r, c = max(0, d - n + 1), min(d, n - 1)
            while r < n and c >= 0: out.append((r, c)); r += 1; c -= 1
    return out


ZZ = _zigzag(BLOCK)
ZR, ZC = np.array([r for r, c in ZZ]), np.array([c for r, c in ZZ])
_LM = None


def landmarker():
    global _LM
    if _LM is None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        _LM = mp_vision.FaceLandmarker.create_from_options(mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(C.DATA / "face_landmarker.task")), num_faces=1))
    return _LM


def dct_vec(frame_rgb, box):
    x1, y1, x2, y2 = box
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    patch = cv2.resize(gray[y1:y2, x1:x2], (PATCH, PATCH), interpolation=cv2.INTER_AREA).astype(np.float32)
    return dctn(patch, norm="ortho")[:BLOCK, :BLOCK][ZR, ZC].astype(np.float32)


def lip_box(frame_rgb):
    import mediapipe as mp
    h, w = frame_rgb.shape[:2]
    res = landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb)))
    if not res.face_landmarks: return None
    lm = res.face_landmarks[0]
    xs = [lm[i].x * w for i in LIP]; ys = [lm[i].y * h for i in LIP]
    b = (max(0, int(min(xs)) - PAD), max(0, int(min(ys)) - PAD), min(w - 1, int(max(xs)) + PAD), min(h - 1, int(max(ys)) + PAD))
    return b if b[2] > b[0] and b[3] > b[1] else None


def bg_patch_box(gbox, h, w):
    mode, bb = C.background_region(gbox, h, w)
    if mode == "corner_patch":
        return mode, bb
    x1, y1, x2, y2 = gbox
    strips = {"top": (0, 0, w, y1), "bottom": (0, y2, w, h), "left": (0, 0, x1, h), "right": (x2, 0, w, h)}
    name, b = max(strips.items(), key=lambda kv: max(0, kv[1][2] - kv[1][0]) * max(0, kv[1][3] - kv[1][1]))
    if (b[2] - b[0]) < 4 or (b[3] - b[1]) < 4: return "none", None
    return f"strip_{name}", b


def jobs(set_name):
    if set_name == "f_native":
        s = pd.read_csv(L.FG / "F" / "f_sample.csv"); return [(r.key, r.kind, r.method, r.path) for r in s.itertuples()]
    if set_name == "g_native":
        s = pd.read_csv(L.FG / "G" / "g_sample.csv", dtype={"stem": str}); return [(r.key, r.kind, r.method, r.path) for r in s.itertuples()]
    s = pd.read_csv(C.CX / "c2b_sample.csv")
    if set_name in ("fps25", "res25"): s = s[s.method != "EchoMimic"]
    return [(r.key, r.kind, r.method, r.path if set_name == "native" else str(C.NORM_DIR / set_name / r.relpath)) for r in s.itertuples()]


def extract(path, kind, key, temporal):
    frames, fps = C.read_frames(path)
    n = len(frames)
    out = dict(status="ok", windows=[], lip=[], bg=[], lipT=[], windowsT=[], bg_mode="", fps=np.float32(fps))
    if n < C.MIN_FRAMES: out["status"] = f"too_short:{n}"; return out
    starts = C.window_plan(kind, n)
    gbox = C.detect_bbox(C.select_window(frames, 0) or frames)
    h, w = frames[0].shape[:2]
    bmode, bbox = bg_patch_box(gbox, h, w) if gbox is not None else ("none", None)
    out["bg_mode"] = bmode
    for k, s in enumerate(starts):
        t = n // 2 if kind == "fake" else min(s + 80, n - 1)
        fr = frames[t]
        lb = lip_box(fr)
        if lb is None: continue
        out["windows"].append(k); out["lip"].append(dct_vec(fr, lb))
        out["bg"].append(dct_vec(fr, bbox) if bbox is not None else np.full(64, np.nan, np.float32))
        if temporal and (kind == "fake" or len(out["windowsT"]) < MAX_REAL_WINDOWS_T):
            win = C.select_window(frames, s)
            if win is None: continue
            # lip landmarks every LM_STEP frames, lip box linearly interpolated in between (cost; also avoids per-frame
            # landmark noise shaking the crop); DCT on every frame
            kf = list(range(0, len(win), LM_STEP)) + ([len(win) - 1] if (len(win) - 1) % LM_STEP else [])
            boxes = {i: lip_box(win[i]) for i in kf}
            good = [i for i in kf if boxes[i] is not None]
            if len(good) < max(2, len(kf) // 2): continue
            gb = np.array([boxes[i] for i in good], np.float32)
            idx = np.arange(len(win))
            B = np.stack([np.interp(idx, good, gb[:, j]) for j in range(4)], 1).round().astype(int)
            T = np.stack([dct_vec(f, tuple(B[i])) for i, f in enumerate(win)]).astype(np.float32)
            out["lipT"].append(T.astype(np.float16)); out["windowsT"].append(k)
    if not out["windows"]: out["status"] = "no_lip_landmarks"
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True); ap.add_argument("--temporal", action="store_true")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    js = jobs(a.set)
    if a.dry:
        df = pd.DataFrame(js, columns=["key", "kind", "method", "path"])
        # dry subset: one video per (method, split) so the dry test split has both classes
        src = pd.read_csv(L.FG / "F/f_sample.csv" if a.set == "f_native" else L.FG / "G/g_sample.csv" if a.set == "g_native"
                          else C.CX / "c2b_sample.csv", dtype={"stem": str})
        df["split"] = df.key.map(dict(zip(src.key, src.split)))
        keep = set(df.groupby(["method", "split"]).head(1).key)
        js = [j for j in js if j[0] in keep]
    js = js[a.shard::a.nshards]
    outdir = I / "extract" / a.set; outdir.mkdir(parents=True, exist_ok=True)
    t0, ok, bad = time.time(), 0, 0
    for i, (key, kind, method, path) in enumerate(js):
        o = outdir / f"{key}.npz"
        if o.exists(): continue
        if not os.path.exists(path): print(f"missing input, skipped: {path}", flush=True); continue
        try:
            d = extract(path, kind, key, a.temporal)
        except Exception as e:
            d = dict(status=f"error:{type(e).__name__}:{str(e)[:100]}", windows=[], lip=[], bg=[], lipT=[], windowsT=[])
        arr = dict(key=key, kind=kind, method=method, status=d["status"], bg_mode=d.get("bg_mode", ""), fps=d.get("fps", np.float32(0)),
                   windows=np.array(d["windows"], np.int32), windowsT=np.array(d["windowsT"], np.int32),
                   lip=np.array(d["lip"], np.float32).reshape(-1, 64), bg=np.array(d["bg"], np.float32).reshape(-1, 64),
                   lipT=np.array(d["lipT"], np.float16).reshape(-1, 160, 64))
        tmp = o.with_name(o.name + ".tmp.npz"); np.savez(tmp, **arr); tmp.replace(o)
        ok += d["status"] == "ok"; bad += d["status"] != "ok"
        if (i + 1) % 100 == 0:
            print(f"[{a.set} {a.shard}] {i + 1}/{len(js)} ok={ok} bad={bad} {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"[{a.set} {a.shard}] DONE ok={ok} bad={bad} {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); sys.exit(1)

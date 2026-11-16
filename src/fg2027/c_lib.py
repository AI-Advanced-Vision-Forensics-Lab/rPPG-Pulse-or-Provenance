"""
c_lib.py — shared code for the C experiments (talking-face control experiments).

Signal extraction is COPIED from the August/Paper-1 code so the originals stay untouched:
  RhythmFormer window  extract_waveforms_celebdf.py  (bbox re-detected per window, 128x128
                       INTER_AREA crops, clip-level z-score, UBFC_cross weights)
  green / CHROM        extract_green_chrom.py        (one bbox per video from the first window,
                       per-frame spatial RGB mean, CHROM = X - alpha*Y, no filtering)
  CLIP frames          extract_frames.py + extract_clip_features.py (10 frames at int(total*i/10),
                       first detection, w/h each x1.5, 299x299, JPEG q90, center-crop fallback)
New in the C experiments (documented in decisions.md):
  background patch traces (C3a), frame-shuffled RhythmFormer (C3b), RGB statistics (C3d).
"""

import os
import re
import sys
import zlib
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import cv2
import numpy as np

import fglib as L

DATA       = L.DATA
CELEB      = DATA / "Celeb-DF-v3"
TF_METHODS = ["AniTalker", "EchoMimic", "EDTalk", "FLOAT", "IP_LAP", "Real3DPortrait", "SadTalker"]
CX         = L.FG / "C"                      # all C outputs
NORM_DIR   = DATA / "normalized_tf"          # transcoded videos (C2b)
N_FRAMES, SIZE, EXPAND, MIN_FRAMES, STRIDE = 160, 128, 1.5, 60, 60
TFLITE     = DATA / "blaze_face_short_range.tflite"


def dry_subset(df):
    """Dry runs: one video per (method, split) so every split (incl. test) is represented."""
    return df.groupby(["method", "split"]).head(1)


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


# ── video list / identity split ───────────────────────────────────────────────

def tf_videos():
    """All TF fakes + Celeb-real videos: DataFrame key, kind, method, stem, path, identity, split."""
    rows = []
    for m in TF_METHODS:
        for p in sorted((CELEB / "Celeb-synthesis" / "TalkingFace" / m).glob("*.mp4")):
            rows.append(dict(key=f"{m}__{p.stem}", kind="fake", method=m, stem=p.stem, path=str(p)))
    for p in sorted((CELEB / "Celeb-real").glob("*.mp4")):
        rows.append(dict(key=p.stem, kind="real", method="Celeb-real", stem=p.stem, path=str(p)))
    import pandas as pd
    df = pd.DataFrame(rows)
    df["identity"] = df.stem.str.split("_").str[0]
    df["split"] = np.where(df.identity.isin(L.TEST_IDS), "test",
                           np.where(df.identity.isin(L.VAL_IDS), "val", "train"))
    return df


# ── face detection / crops (copied) ───────────────────────────────────────────

_DET = None


def detector():
    global _DET
    if _DET is None:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
        _DET = mp_vision.FaceDetector.create_from_options(mp_vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(TFLITE)), min_detection_confidence=0.5))
    return _DET


def detect_bbox(frames):
    """extract_waveforms_celebdf.detect_bbox == extract_green_chrom.detect_face."""
    import mediapipe as mp
    for f in frames[:30]:
        res = detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f)))
        if not res.detections:
            continue
        det = max(res.detections, key=lambda d: d.categories[0].score)
        bb = det.bounding_box
        h, w = f.shape[:2]
        cx, cy = bb.origin_x + bb.width / 2, bb.origin_y + bb.height / 2
        side = max(bb.width, bb.height) * EXPAND
        return (int(max(0, cx - side / 2)), int(max(0, cy - side / 2)),
                int(min(w, cx + side / 2)), int(min(h, cy + side / 2)))
    return None


def read_frames(path, max_frames=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while max_frames is None or len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, fps


def window_plan(kind, n):
    """Window start frames: fake -> [0]; real -> 0, 60, ... (extract_waveforms_celebdf)."""
    if kind == "fake":
        return [0]
    return list(range(0, max(1, n - N_FRAMES + 1), STRIDE))


def select_window(frames, start):
    """Fake (start 0) and real windows: slice 160; if 60..159 frames -> linspace stretch."""
    w = frames[start:start + N_FRAMES]
    if len(w) < MIN_FRAMES:
        return None
    if len(w) < N_FRAMES:
        idx = np.linspace(0, len(w) - 1, N_FRAMES).round().astype(int)
        w = [w[i] for i in idx]
    return w


def chrom_signal(rgb):
    R, G, B = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    X = 3.0 * R - 2.0 * G
    Y = 1.5 * R + G - 1.5 * B
    alpha = (X.std() + 1e-8) / (Y.std() + 1e-8)
    return (X - alpha * Y).astype(np.float32)


def background_region(bbox, h, w):
    """C3a: square patch of the face-box size in the frame corner farthest from the face box,
    if it does not overlap the expanded box; otherwise the mask of everything outside the box."""
    x1, y1, x2, y2 = bbox
    sw, sh = x2 - x1, y2 - y1
    cands = [(0, 0), (w - sw, 0), (0, h - sh), (w - sw, h - sh)]
    fcx, fcy = (x1 + x2) / 2, (y1 + y2) / 2
    best = None
    for (px, py) in cands:
        if px < 0 or py < 0:
            continue
        overlap = not (px + sw <= x1 or px >= x2 or py + sh <= y1 or py >= y2)
        if overlap:
            continue
        d = (px + sw / 2 - fcx) ** 2 + (py + sh / 2 - fcy) ** 2
        if best is None or d > best[0]:
            best = (d, (px, py, px + sw, py + sh))
    if best is not None:
        return "corner_patch", best[1]
    return "outside_box", bbox


def rgb_means(frames, bbox, mode="box"):
    x1, y1, x2, y2 = bbox
    out = np.zeros((len(frames), 3), np.float32)
    if mode == "outside_box":
        for i, f in enumerate(frames):
            tot = f.reshape(-1, 3).sum(0, dtype=np.float64)
            inner = f[y1:y2, x1:x2].reshape(-1, 3).sum(0, dtype=np.float64)
            n_out = f.shape[0] * f.shape[1] - (y2 - y1) * (x2 - x1)
            out[i] = (tot - inner) / max(n_out, 1)
        return out
    for i, f in enumerate(frames):
        out[i] = f[y1:y2, x1:x2].mean(axis=(0, 1))
    return out


def spatial_std(frames, bbox):
    x1, y1, x2, y2 = bbox
    return np.stack([f[y1:y2, x1:x2].reshape(-1, 3).std(0) for f in frames]).astype(np.float32)


def shuffle_perm(key, k):
    """Deterministic within-window frame permutation for C3b."""
    rs = np.random.RandomState(zlib.crc32(f"{key}#w{k}".encode()) & 0x7FFFFFFF)
    return rs.permutation(N_FRAMES)


# ── RhythmFormer (copied) ─────────────────────────────────────────────────────

_RF = None


def rhythmformer(device):
    global _RF
    if _RF is None:
        import torch
        import rppg_paths as RP; repo = RP.RHYTHMFORMER   # release: fglib put rppg_paths on sys.path
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from neural_methods.model.RhythmFormer import RhythmFormer
        m = RhythmFormer()
        state = torch.load(repo / "PreTrainedModels" / "UBFC_cross_RhythmFormer.pth", map_location="cpu",
                           weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
        miss, unexp = m.load_state_dict(state, strict=False)
        assert not miss and not unexp
        _RF = m.to(device).eval()
    return _RF


def rf_waveform(window, device, perm=None):
    """frames_to_waveform: per-window bbox, 128x128 crops, clip z-score, RhythmFormer."""
    import torch
    bbox = detect_bbox(window)
    if bbox is None:
        raise ValueError("No face detected in first 30 frames")
    x1, y1, x2, y2 = bbox
    crops = np.stack([cv2.resize(f[y1:y2, x1:x2], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                      for f in window]).astype(np.float32)
    mean, std = crops.mean(), crops.std()
    if std < 1e-6:
        raise ValueError("Degenerate crop")
    crops = (crops - mean) / std
    outs = []
    for order in ([None] if perm is None else [None, perm]):
        c = crops if order is None else crops[order]
        t = torch.from_numpy(np.ascontiguousarray(c)).permute(0, 3, 1, 2).unsqueeze(0).contiguous().to(device)
        with torch.no_grad():
            outs.append(rhythmformer(device)(t).squeeze(0).cpu().numpy().astype(np.float32))
    return outs


# ── one video → all C signals ─────────────────────────────────────────────────

def extract_video(path, kind, key, with_rf, device="cuda"):
    """Returns dict of per-window arrays (empty windows list if nothing usable)."""
    max_frames = N_FRAMES if kind == "fake" else None
    frames, fps = read_frames(path, max_frames=max_frames)
    n = len(frames)
    out = dict(fps=np.float32(fps), n_read=np.int32(n), windows=[], rppg=[], rppg_shuf=[], green=[], chrom=[],
               bg_green=[], bg_chrom=[], rgb_mean=[], rgb_tstd=[], rgb_sstd=[], bg_mode="", status="ok")
    if n < MIN_FRAMES:
        out["status"] = f"too_short:{n}"; return out
    starts = window_plan(kind, n)
    wins = [(k, s, select_window(frames, s)) for k, s in enumerate(starts)]
    wins = [(k, s, w) for k, s, w in wins if w is not None]
    if not wins:
        out["status"] = "no_window"; return out
    gbox = detect_bbox(wins[0][2])                       # green/CHROM: one box per video
    if gbox is None:
        out["status"] = "no_face"; return out
    h, w_ = frames[0].shape[:2]
    bmode, bbox_bg = background_region(gbox, h, w_)
    out["bg_mode"] = bmode
    for k, s, win in wins:
        try:
            if with_rf:
                rf, rf_s = rf_waveform(win, device, perm=shuffle_perm(key, k))
            rgb = rgb_means(win, gbox)
            bg = rgb_means(win, bbox_bg, mode="outside_box" if bmode == "outside_box" else "box")
        except ValueError:
            continue                                     # window without face (RF) -> skipped
        out["windows"].append(k)
        if with_rf:
            out["rppg"].append(rf); out["rppg_shuf"].append(rf_s)
        out["green"].append(rgb[:, 1].copy()); out["chrom"].append(chrom_signal(rgb))
        out["bg_green"].append(bg[:, 1].copy()); out["bg_chrom"].append(chrom_signal(bg))
        out["rgb_mean"].append(rgb.mean(0)); out["rgb_tstd"].append(rgb.std(0))
        out["rgb_sstd"].append(spatial_std(win, gbox).mean(0))
    if not out["windows"]:
        out["status"] = "no_face_rf"
    return out


def save_npz(path, d):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    arrs = {}
    for k, v in d.items():
        if isinstance(v, list):
            arrs[k] = np.asarray(v, dtype=np.float32 if k != "windows" else np.int32) if v else np.zeros((0,), np.float32)
        else:
            arrs[k] = np.asarray(v)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


# ── CLIP frames (copied from extract_frames.py / extract_clip_features.py) ──────

def clip_frames(path):
    """10 crops (PIL RGB) exactly as extract_frames.py wrote them (JPEG q90 round-trip)."""
    import mediapipe as mp
    from PIL import Image
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release(); return None, "no_frames"
    idxs = [min(int(total * i / 10), total - 1) for i in range(10)]
    ims, n_miss, n_fail = [], 0, 0
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            n_fail += 1; continue
        h, w = frame.shape[:2]
        res = detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        crop = None
        if res.detections:
            bb = res.detections[0].bounding_box
            cx, cy = bb.origin_x + bb.width / 2, bb.origin_y + bb.height / 2
            hw, hh = bb.width * 1.5 / 2, bb.height * 1.5 / 2
            x1, x2 = max(0, int(cx - hw)), min(w, int(cx + hw))
            y1, y2 = max(0, int(cy - hh)), min(h, int(cy + hh))
            c = frame[y1:y2, x1:x2]
            if c.size:
                crop = cv2.resize(c, (299, 299))
        if crop is None:
            s = min(h, w); y0, x0 = (h - s) // 2, (w - s) // 2
            crop = cv2.resize(frame[y0:y0 + s, x0:x0 + s], (299, 299)); n_miss += 1
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        import io
        ims.append(Image.open(io.BytesIO(buf.tobytes())).convert("RGB"))   # original: PIL decode of the JPG
    cap.release()
    if not ims:
        return None, "read_failed"
    return ims, f"ok miss={n_miss} fail={n_fail}"

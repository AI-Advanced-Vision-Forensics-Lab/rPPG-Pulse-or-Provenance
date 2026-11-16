#!/usr/bin/env python3
"""
t1_extract.py — T1: matched (window-0) feature store for EVERY Celeb-DF++ and FF++ video (same video list and keys as
extract_frames.py / extract_xception_features.py). One decoding pass over frames 0–159 per video:
  CLIP ViT-L/14   crops at frames 0, 16, …, 144 (BlazeFace first detection, 1.5x box, 299x299, JPEG q90 round-trip, centre-crop
                  fallback — c_lib.clip_frames / extract_frames.py protocol); mean of the 10 encode_image embeddings (fp32, no norm)
  Xception        the SAME 10 crops; timm 'xception' (ImageNet, num_classes=0), resolve_model_data_config + create_transform as
                  extract_xception_features.py; mean of the 10 2048-d features
  lip DCT         frame 80 (centre of window 0) for reals AND fakes: i_extract.lip_box (landmarks 61/291/0/17, 20 px pad) +
                  i_extract.dct_vec (64x64 gray patch, orthonormal DCT, top-left 8x8 zigzag) — extract_dct_celebdf protocol
Videos with fewer than 160 decodable frames → status too_short (excluded from the matched cache).
Output: results/fg2027/T/feat/<dataset>/<key>.npz  (clip, xcep, dct, n_read, n_total, status, crop_miss)
Usage: t1_extract.py --shard i --nshards n [--dry] [--only celeb|ff]
"""

import argparse
import io
import os
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
import cv2
import numpy as np

import c_lib as C
import fglib as L
import i_extract as IE

OD = L.FG / "T" / "feat"
IDX = [int(160 * i / 10) for i in range(10)]
assert max(IDX) < 160
DCT_FRAME = 80


def jobs():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import extract_frames as EF
    out = []
    for src_dir, out_dir, prefix, desc in EF.build_tasks():
        ds = "ff" if desc.startswith("FF++") else "celeb"
        sd = Path(src_dir)
        if ds == "ff" and not sd.exists():             # U4: task-list FF++ paths carry an extra <method>/ level not present on disk
            sd = Path(str(sd).replace("FaceForensics++/original/original_sequences", "FaceForensics++/original_sequences"))
            for m in L.FF_METHODS: sd = Path(str(sd).replace(f"FaceForensics++/{m}/manipulated_sequences", "FaceForensics++/manipulated_sequences"))
        for p in sorted(sd.glob("*.mp4")):
            out.append((ds, prefix + p.stem, str(p), desc))
    return out


def crop(frame):
    import mediapipe as mp
    from PIL import Image
    h, w = frame.shape[:2]
    res = C.detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    c_, miss = None, 0
    if res.detections:
        bb = res.detections[0].bounding_box
        cx, cy = bb.origin_x + bb.width / 2, bb.origin_y + bb.height / 2
        hw, hh = bb.width * 1.5 / 2, bb.height * 1.5 / 2
        x1, x2 = max(0, int(cx - hw)), min(w, int(cx + hw)); y1, y2 = max(0, int(cy - hh)), min(h, int(cy + hh))
        c = frame[y1:y2, x1:x2]
        if c.size: c_ = cv2.resize(c, (299, 299))
    if c_ is None:
        s = min(h, w); y0, x0 = (h - s) // 2, (w - s) // 2
        c_ = cv2.resize(frame[y0:y0 + s, x0:x0 + s], (299, 299)); miss = 1
    ok, buf = cv2.imencode(".jpg", c_, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Image.open(io.BytesIO(buf.tobytes())).convert("RGB"), miss


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--only")
    a = ap.parse_args()
    import clip, timm, torch
    from timm.data import create_transform, resolve_model_data_config
    torch.set_num_threads(2)
    cm, prep = clip.load("ViT-L/14", device="cuda")
    xm = timm.create_model("xception", pretrained=True, num_classes=0).cuda().eval()
    xt = create_transform(**resolve_model_data_config(xm), is_training=False)
    js = jobs()
    if a.only: js = [j for j in js if j[0] == a.only]
    if a.dry:
        seen, sel = {}, []
        for j in js:
            if seen.get(j[3], 0) < 2: sel.append(j); seen[j[3]] = seen.get(j[3], 0) + 1
        js = sel
    js = js[a.shard::a.nshards]
    for ds, key, path, desc in js:
        o = OD / ds / f"{key}.npz"
        if o.exists(): continue
        o.parent.mkdir(parents=True, exist_ok=True)
        out = dict(key=key, dataset=ds, group=desc)
        try:
            cap = cv2.VideoCapture(path); ims, miss, n, dct = [], 0, 0, None
            out["n_total"] = np.int32(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            while n < 160:
                ok, fr = cap.read()
                if not ok: break
                if n in IDX:
                    im, m_ = crop(fr); ims.append(im); miss += m_
                if n == DCT_FRAME:
                    rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB); b = IE.lip_box(rgb)
                    dct = IE.dct_vec(rgb, b) if b is not None else None
                n += 1
            cap.release()
            out["n_read"] = np.int32(n)
            if n < 160: out["status"] = "too_short"
            elif dct is None: out["status"] = "no_lip_landmarks"
            else:
                with torch.no_grad():
                    out["clip"] = cm.encode_image(torch.stack([prep(i) for i in ims]).cuda()).float().mean(0).cpu().numpy().astype(np.float32)
                    out["xcep"] = xm(torch.stack([xt(i) for i in ims]).cuda()).float().mean(0).cpu().numpy().astype(np.float32)
                out["dct"] = dct.astype(np.float32); out["crop_miss"] = np.int32(miss); out["status"] = "ok"
        except Exception as e:
            out["status"] = f"error: {type(e).__name__}: {str(e)[:80]}"
        tmp = o.with_name(o.name + ".tmp.npz"); np.savez(tmp, **out); tmp.replace(o)
    print("t1_extract done", a.shard)


if __name__ == "__main__":
    try: main()
    except Exception: traceback.print_exc(); sys.stdout.flush(); os._exit(1)
    sys.stdout.flush(); os._exit(0)

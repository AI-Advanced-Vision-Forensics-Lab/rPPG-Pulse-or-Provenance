#!/usr/bin/env python3
"""
s_clip.py — S2/S3: CLIP ViT-L/14 features under matched temporal sampling. Same protocol as c_clip.py / c_lib.clip_frames
(BlazeFace on each sampled frame, 1.5x box, 299x299, JPEG q90 round-trip, centre-crop fallback; mean of the 10 per-frame
encode_image embeddings, fp32, no L2 normalisation) EXCEPT the 10 frames are taken from window 0 only: frames 0, 16, …, 144
(the original spreads them over the whole video, so long real videos and short fakes were sampled over different spans).
Videos: the R1 matched sets (extraction ok, >= 160 native frames): native, f_native, yt_native, g_native (reals only — FF++ reals
are used only as a held-out real set).  Output: results/fg2027/S/clip/<set>/<key>.npy
Usage: s_clip.py --set <set> --shard i --nshards n [--dry]
"""

import argparse
import io
import sys
import traceback

sys.dont_write_bytecode = True
import cv2
import numpy as np

import c_lib as C
import fglib as L
import r_extract as RX
import r_lib as R

OD = L.FG / "S" / "clip"
IDX = [int(160 * i / 10) for i in range(10)]          # 0, 16, …, 144
assert max(IDX) < 160                                   # inside window 0 (frames 0–159), the window every trace model uses


def frames_w0(path):
    import mediapipe as mp
    from PIL import Image
    cap = cv2.VideoCapture(str(path)); ims, n_miss = [], 0
    for i in range(max(IDX) + 1):
        ok, frame = cap.read()
        if not ok: break
        if i not in IDX: continue
        h, w = frame.shape[:2]
        res = C.detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        crop = None
        if res.detections:
            bb = res.detections[0].bounding_box
            cx, cy = bb.origin_x + bb.width / 2, bb.origin_y + bb.height / 2
            hw, hh = bb.width * 1.5 / 2, bb.height * 1.5 / 2
            x1, x2 = max(0, int(cx - hw)), min(w, int(cx + hw)); y1, y2 = max(0, int(cy - hh)), min(h, int(cy + hh))
            c = frame[y1:y2, x1:x2]
            if c.size: crop = cv2.resize(c, (299, 299))
        if crop is None:
            s = min(h, w); y0, x0 = (h - s) // 2, (w - s) // 2
            crop = cv2.resize(frame[y0:y0 + s, x0:x0 + s], (299, 299)); n_miss += 1
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        ims.append(Image.open(io.BytesIO(buf.tobytes())).convert("RGB"))
    cap.release()
    return ims, n_miss


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    import clip, torch
    torch.set_num_threads(2)
    model, prep = clip.load("ViT-L/14", device="cuda")
    keep = set(R.video_set(a.set, 160, need_rf=False))
    js = [j for j in RX.jobs(a.set) if j[0] in keep and (a.set != "g_native" or j[1] == "real")]
    if a.dry:                                   # stratified subset: 4 per (class, split), 12 YouTube — every dry split has both classes
        mt, cnt, sel = R.meta(a.set), {}, []
        for j in js:
            g = (j[1], mt[j[0]][3]); n = 12 if a.set == "yt_native" else 4
            if cnt.get(g, 0) < n: sel.append(j); cnt[g] = cnt.get(g, 0) + 1
        js = sel
    js = js[a.shard::a.nshards]
    od = OD / a.set; od.mkdir(parents=True, exist_ok=True)
    for key, kind, path in js:
        o = od / f"{key}.npy"
        if o.exists(): continue
        try:
            ims, miss = frames_w0(path)
            if len(ims) < 10: print("SKIP short", key); continue
            with torch.no_grad():
                f = model.encode_image(torch.stack([prep(im) for im in ims]).cuda()).float().mean(0).cpu().numpy()
            tmp = o.with_name(o.name + ".tmp.npy"); np.save(tmp, f.astype(np.float32)); tmp.replace(o)
        except Exception as e:
            print("FAIL", key, type(e).__name__, e)
    print("s_clip done", a.set, a.shard)


if __name__ == "__main__":
    import os
    try: main()
    except Exception: traceback.print_exc(); sys.stdout.flush(); os._exit(1)
    sys.stdout.flush(); os._exit(0)

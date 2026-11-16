#!/usr/bin/env python3
"""
q1_lp_realcrop.py — real counterpart for Q1 mode (b) (runs in the LivePortrait environment, imports only LivePortrait).
Mode (b) outputs LivePortrait's 512×512 face crop of the SOURCE image (the video's first frame), animated. The matching real
video is the same crop applied to every real frame: LivePortrait's own Cropper.crop_source_image on the first frame gives the
affine M_o2c (insightface landmarks, scale 2.3, vy −0.125, rotation — LivePortrait defaults), and every one of the first 300
real frames is warped with LivePortrait's _transform_img(M_o2c, 512). Output: <out>/real_crop/<key>.mp4 (libx264 CRF 10).
"""

import argparse
import csv
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import rppg_paths as RP   # release: paths from configs/paths.json
LP = str(RP.LIVEPORTRAIT)
sys.path.insert(0, LP); os.chdir(LP)
import cv2                                                   # noqa: E402
import numpy as np                                           # noqa: E402
from src.config.crop_config import CropConfig                # noqa: E402
from src.utils.cropper import Cropper                        # noqa: E402
from src.utils.crop import _transform_img                    # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", required=True); ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.sample)))[: a.limit]
    od = os.path.join(a.out, "real_crop"); os.makedirs(od, exist_ok=True)
    cfg = CropConfig(); cropper = Cropper(crop_cfg=cfg)
    for r in rows:
        out = os.path.join(od, f"{r['key']}.mp4")
        if os.path.exists(out): continue
        src = cv2.cvtColor(cv2.imread(os.path.join(a.inputs, f"{r['key']}_src.png")), cv2.COLOR_BGR2RGB)
        ret = cropper.crop_source_image(src, cfg)
        if ret is None: print("no face", r["key"]); continue
        M = ret["M_o2c"]
        cap = cv2.VideoCapture(r["path"]); fps = cap.get(cv2.CAP_PROP_FPS)
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "512x512", "-r", f"{fps}", "-i", "-",
                              "-c:v", "libx264", "-crf", "10", "-preset", "medium", "-pix_fmt", "yuv420p", out + ".tmp.mp4"], stdin=subprocess.PIPE)
        n = 0
        while n < 300:
            ok, f = cap.read()
            if not ok: break
            p.stdin.write(np.ascontiguousarray(_transform_img(f, M, dsize=512)).tobytes()); n += 1
        cap.release(); p.stdin.close(); p.wait()
        if p.returncode == 0: os.replace(out + ".tmp.mp4", out)
    print("real_crop done")


if __name__ == "__main__":
    main()

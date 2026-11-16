#!/usr/bin/env python3
"""
t6_tps_generate.py — T6 self-reenactment with Thin-Plate-Spline Motion Model (runs in the TPSMM environment; imports only TPSMM + its deps).
Per clip (T/q2/inputs from t6.py prepare): source = the clip's own first-frame face crop (256x256 PNG), driving = the same clip's
300-frame 256x256 crop video; TPSMM demo.load_checkpoints / demo.make_animation with config/vox-256.yaml + checkpoints/vox.pth.tar,
mode 'relative' (the demo default; the source is the driving clip's own frame 0, as LivePortrait mode a/b). Output: the generated
256x256 crop video = mode (b) (no paste-back) → T/q2/gen/b_tps/<key>.mp4 (libx264 CRF 10, clip fps). Paste-back (mode a) is done in
t6.py paste. Usage: t6_tps_generate.py --sample CSV --q2 DIR [--shard i --nshards n] [--limit k]
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import imageio
import torch
from skimage import img_as_ubyte
from skimage.transform import resize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import rppg_paths as RP   # release: paths from configs/paths.json
TPS = str(RP.TPSMM); sys.path.insert(0, TPS); os.chdir(TPS)
from demo import load_checkpoints, make_animation   # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--sample", required=True); ap.add_argument("--q2", required=True)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--limit", type=int)
a = ap.parse_args()
torch.manual_seed(2027); np.random.seed(2027)
dev = torch.device("cuda")
inp, kp, dense, avd = load_checkpoints(config_path="config/vox-256.yaml", checkpoint_path="checkpoints/vox.pth.tar", device=dev)
s = pd.read_csv(a.sample).iloc[a.shard::a.nshards]
if a.limit: s = s.head(a.limit)
od = os.path.join(a.q2, "gen", "b_tps"); os.makedirs(od, exist_ok=True)
for r in s.itertuples():
    out = os.path.join(od, f"{r.key}.mp4")
    src = os.path.join(a.q2, "inputs", f"{r.key}_src.png"); drv = os.path.join(a.q2, "inputs", f"{r.key}_crop.mp4")
    if os.path.exists(out) or not (os.path.exists(src) and os.path.exists(drv)): continue
    source = resize(imageio.imread(src)[..., :3], (256, 256))
    rd = imageio.get_reader(drv); driving = [resize(f, (256, 256))[..., :3] for f in rd]; rd.close()
    with torch.no_grad():
        pred = make_animation(source, driving, inp, kp, dense, avd, device=dev, mode="relative")
    tmp = out + ".tmp.mp4"
    imageio.mimsave(tmp, [img_as_ubyte(np.clip(f, 0, 1)) for f in pred], fps=float(r.fps), codec="libx264", ffmpeg_params=["-crf", "10"])
    os.replace(tmp, out); print("ok", r.key, len(pred), flush=True)
print("tps generation done", a.shard)

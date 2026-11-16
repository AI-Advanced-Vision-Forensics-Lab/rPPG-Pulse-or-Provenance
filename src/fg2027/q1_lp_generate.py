#!/usr/bin/env python3
"""
q1_lp_generate.py — Q1 self-reenactment with the official LivePortrait (runs in the LivePortrait environment, imports only LivePortrait).
One process per mode; the model is loaded once and every video of the (sharded) sample is processed:
  a   source = the video's own first frame (PNG), driving = the same 300-frame clip, paste-back ON (animated face pasted into
      the source image; body/background = frozen first frame), relative motion (default)
  a2  source = the clip itself (video-to-video), driving = the same clip, paste-back ON, absolute motion (each frame
      reconstructed from its own pose: the real per-frame background and body are kept) — added to match the spec's intent
      "generated face pasted into the real frame, real background kept"
  b   source = first frame, driving = the clip, paste-back OFF: the 512×512 face-crop output, entirely generated
Driving video face cropping ON (driving clips are full frames). Other options: LivePortrait defaults (half precision, stitching).
Output: <out>/<mode>/<key>.mp4 (LivePortrait's own encode; re-encoded later by q1_common.py).
Usage: python q1_lp_generate.py --mode a --sample q1_sample.csv --inputs DIR --out DIR [--shard i --nshards n] [--limit k]
"""

import argparse
import csv
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import rppg_paths as RP   # release: paths from configs/paths.json
LP = str(RP.LIVEPORTRAIT)
sys.path.insert(0, LP); os.chdir(LP)
from src.config.argument_config import ArgumentConfig      # noqa: E402
from src.config.crop_config import CropConfig               # noqa: E402
from src.config.inference_config import InferenceConfig     # noqa: E402
from src.live_portrait_pipeline import LivePortraitPipeline  # noqa: E402
import src.live_portrait_pipeline as _lpp                   # noqa: E402

_i2v = _lpp.images2video
def _no_concat(*args, **kw):                                # skip the side-by-side preview video (not used; saves time)
    wfp = kw.get("wfp") or (args[1] if len(args) > 1 else "")
    if str(wfp).endswith("_concat.mp4"): return None
    return _i2v(*args, **kw)
_lpp.images2video = _no_concat


def partial(cls, kw):
    return cls(**{k: v for k, v in kw.items() if hasattr(cls, k)})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", required=True); ap.add_argument("--sample", required=True)
    ap.add_argument("--inputs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--limit", type=int)
    ap.add_argument("--use-template", action="store_true", help="drive with <key>_drv.pkl when it exists (written by mode a)")
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    keys = [r["key"] for r in csv.DictReader(open(a.sample))][a.shard::a.nshards]
    if a.reverse: keys = keys[::-1]                              # extra helpers start from the end; finished outputs are skipped
    if a.limit: keys = keys[:a.limit]
    od = os.path.join(a.out, a.mode); tmpd = os.path.join(a.out, f"_tmp_{a.mode}_{a.shard}{'r' if a.reverse else ''}"); os.makedirs(od, exist_ok=True); os.makedirs(tmpd, exist_ok=True)
    base = dict(flag_crop_driving_video=True, flag_pasteback=(a.mode != "b"), flag_relative_motion=(a.mode != "a2"), output_dir=tmpd)
    args0 = ArgumentConfig(source=os.path.join(a.inputs, f"{keys[0]}_src.png"), driving=os.path.join(a.inputs, f"{keys[0]}_drv.mp4"), **base)
    pipe = LivePortraitPipeline(inference_cfg=partial(InferenceConfig, args0.__dict__), crop_cfg=partial(CropConfig, args0.__dict__))
    t0 = time.time(); done = 0
    for k in keys:
        out = os.path.join(od, f"{k}.mp4")
        if os.path.exists(out): continue
        drv_vid = os.path.join(a.inputs, f"{k}_drv.mp4"); pkl = os.path.join(a.inputs, f"{k}_drv.pkl")
        src = drv_vid if a.mode == "a2" else os.path.join(a.inputs, f"{k}_src.png")
        drv = drv_vid
        if a.use_template and os.path.exists(pkl):      # motion template of the same clip (identical motion; skips re-cropping)
            try:
                import pickle; pickle.load(open(pkl, "rb")); drv = pkl
            except Exception:
                drv = drv_vid
        try:
            pipe.execute(ArgumentConfig(source=src, driving=drv, **base))
            name = f"{os.path.splitext(os.path.basename(src))[0]}--{os.path.splitext(os.path.basename(drv))[0]}.mp4"
            if not os.path.exists(os.path.join(tmpd, name)):
                name = [f for f in os.listdir(tmpd) if f.endswith(".mp4") and not f.endswith("_concat.mp4")][0]
            shutil.move(os.path.join(tmpd, name), out + ".tmp.mp4"); os.replace(out + ".tmp.mp4", out)
            for f in os.listdir(tmpd): os.remove(os.path.join(tmpd, f))
            done += 1
        except Exception as e:
            print(f"FAIL {k} {a.mode}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        print(f"[{a.mode} {a.shard}] {done}/{len(keys)} {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"[{a.mode} {a.shard}] DONE {done}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
t5_o3.py — T5: o3.py under MATCHED temporal sampling: identical except the 8 crops are taken from window 0 (frames 0, 20, …, 140,
decoded sequentially from frame 0) and videos with fewer than 160 frames get no crops (excluded from training and test).
Run through t_root.py so every output lands in T/root/ (crops in T/root/O/o3_crops).

Original description (o3.py):
o3.py — O3 (optional): end-to-end check of the L2 overlap limitation with a fine-tuned image model.

Data: official Celeb-DF++ split (L1). Training subset = up to 300 official-train fakes per method (RandomState 2027) + all
official-train reals (Celeb-real + YouTube-real); test = all official-test items.
Crops: 8 evenly spaced frames per video (indices total·i/8), MediaPipe BlazeFace first detection, 1.5× box, resized to
299×299, centre-crop fallback — c_lib.clip_frames' protocol (= extract_frames.py) with 8 frames instead of 10; JPEG q95.
Model: timm legacy_xception, ImageNet weights, 1 output; input normalised with the model's mean/std (0.5); horizontal flip
augmentation; AdamW lr 1e-4, weight decay 1e-4, batch 32, 3 epochs, BCE with pos_weight = n_real/n_fake (frames),
mixed precision (bf16 autocast); deterministic mode (cuDNN-only fallback if an op has no deterministic kernel).
Conditions: full; overlap_removed (all overlapping training items, = L2 rm_both, removed from the training subset);
random_removed (the same number of items per group removed at random from the training subset).
Video score = mean of the 8 frame probabilities; standard outputs → C/raw/O3/indata_<condition>/xception_ft/s<seed>.*
A hard deadline (env O3_DEADLINE_UTC, ISO time) aborts a run before writing anything if reached.
Usage: o3.py crops --shard i --nshards n [--dry] ;  o3.py train --spec '{"condition":..,"seed":..}' [--dry]
"""

import argparse
import io
import json
import os
import sys
import time
from datetime import datetime, timezone

sys.dont_write_bytecode = True
import cv2
import numpy as np
import pandas as pd

import c_lib as C
import fglib as L

OD = L.FG / "O"
CROPS = OD / "o3_crops"
NF = 8


def items(dry=False):
    it = pd.read_csv(L.FG / "L" / "l1_items.csv", keep_default_na=False, dtype=str)
    it["vid"] = [s if k == "real" else f"{m}__{s}" for s, k, m in zip(it.stem, it.kind, it.method)]
    it["path_abs"] = [str(L.DATA / "Celeb-DF-v3" / p) for p in it.path]
    tr, te = it[it.split == "train"], it[it.split == "test"]
    rs = np.random.RandomState(2027)
    parts = [tr[tr.kind == "real"]]
    for m, g in tr[tr.kind == "fake"].groupby("method"):
        parts.append(g.iloc[sorted(rs.choice(len(g), min(300, len(g)), replace=False))])
    sub = pd.concat(parts + [te]).reset_index(drop=True)
    if dry: sub = sub.groupby(["method", "split"]).head(3)
    return sub


def crops_of(path):
    import mediapipe as mp
    idx = [int(160 * i / NF) for i in range(NF)]                    # 0, 20, …, 140: inside window 0
    cap = cv2.VideoCapture(path); frames, n = {}, 0
    while n < 160:
        ok, frame = cap.read()
        if not ok or frame is None: break
        if n in idx: frames[n] = frame
        n += 1
    cap.release()
    if n < 160: return None                                         # matched rule: videos < 160 frames excluded
    out = []
    for i in idx:
        frame = frames[i]; h, w = frame.shape[:2]
        res = C.detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        crop = None
        if res.detections:
            bb = res.detections[0].bounding_box; cx, cy = bb.origin_x + bb.width / 2, bb.origin_y + bb.height / 2
            hw, hh = bb.width * 1.5 / 2, bb.height * 1.5 / 2
            c = frame[max(0, int(cy - hh)):min(h, int(cy + hh)), max(0, int(cx - hw)):min(w, int(cx + hw))]
            if c.size: crop = cv2.resize(c, (299, 299))
        if crop is None:
            s = min(h, w); y0, x0 = (h - s) // 2, (w - s) // 2; crop = cv2.resize(frame[y0:y0 + s, x0:x0 + s], (299, 299))
        out.append(crop)
    return out


def cmd_crops(a):
    sub = items(a.dry).iloc[a.shard::a.nshards]
    CROPS.mkdir(parents=True, exist_ok=True)
    for r in sub.itertuples():
        o = CROPS / f"{r.vid}.npy"
        if o.exists(): continue
        cs = crops_of(r.path_abs)
        if not cs: continue
        enc = [np.frombuffer(cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes(), np.uint8) for c in cs]
        arr = np.empty(len(enc), dtype=object); arr[:] = enc
        tmp = o.with_name(o.name + ".tmp.npy"); np.save(tmp, arr, allow_pickle=True); tmp.replace(o)
    print("crops done", a.shard)


def deadline():
    d = os.environ.get("O3_DEADLINE_UTC")
    return datetime.fromisoformat(d) if d else None


def cmd_train(a):
    import torch, timm
    import l2, n_l2, night_lib as N
    spec = json.loads(a.spec); cond, sd = spec["condition"], spec["seed"]
    torch.set_num_threads(4)
    try: L.set_determinism()
    except Exception: L.set_determinism(fallback=True)
    sub = items(a.dry)
    sub = sub[[(CROPS / f"{v}.npy").exists() for v in sub.vid]]
    trn = sub[sub.split == "train"]
    pool = set(trn.vid); grp = dict(zip(trn.vid, trn.method))
    it = l2.official(L.load_cache("celeb")[0]) if False else None
    full_it = pd.read_csv(L.FG / "L" / "l1_items.csv", keep_default_na=False, dtype=str)
    full_it["cstem"] = [s if k == "real" else f"{m}__{s}" for s, k, m in zip(full_it.stem, full_it.kind, full_it.method)]
    full_it = full_it.set_index("cstem")
    ov = n_l2.overlap_sets(full_it)["rm_both"] & pool
    if cond == "full": rm = set()
    elif cond == "overlap_removed": rm = ov
    else:
        cnt = pd.Series([grp[v] for v in ov]).value_counts(); rs = np.random.RandomState(2027); rm = set()
        for g in sorted(cnt.index): rm |= set(rs.choice(sorted(v for v in pool if grp[v] == g), int(cnt[g]), replace=False))
    trn = trn[~trn.vid.isin(rm)]
    tst = sub[sub.split == "test"]

    def frames(df):
        X, y, k = [], [], []
        for r in df.itertuples():
            for b in np.load(CROPS / f"{r.vid}.npy", allow_pickle=True):
                X.append(b); y.append(float(r.kind == "fake")); k.append(r.vid)
        return X, np.array(y, np.float32), np.array(k)
    Xtr, ytr, _ = frames(trn); Xte, yte, kte = frames(tst)

    def batch(X, idx, flip=None):
        ims = np.stack([cv2.cvtColor(cv2.imdecode(X[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for i in idx]).astype(np.float32) / 255.0
        if flip is not None: ims[flip] = ims[flip][:, :, ::-1]
        t = torch.from_numpy((ims - 0.5) / 0.5).permute(0, 3, 1, 2).contiguous()
        return t.to(L.DEVICE, non_blocking=True)

    L.seed_all(sd)
    model = timm.create_model("legacy_xception", pretrained=True, num_classes=1).to(L.DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    crit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(ytr == 0).sum() / max(ytr.sum(), 1)], device=L.DEVICE))
    epochs, bs = (1 if a.dry else 3), 32
    g = np.random.RandomState(sd); dl = deadline(); t0 = time.time(); step = 0
    for ep in range(epochs):
        model.train(); order = g.permutation(len(Xtr))
        if a.dry: order = order[:256]
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]; flip = g.rand(len(idx)) < 0.5
            xb = batch(Xtr, idx, flip); yb = torch.from_numpy(ytr[idx]).to(L.DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb).squeeze(1)
            loss = crit(out.float(), yb); opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if dl and step % 50 == 0 and datetime.now(timezone.utc) > dl:
                print("DEADLINE reached during training; run aborted, nothing written"); sys.exit(4)
        print(f"epoch {ep + 1} done {(time.time() - t0) / 60:.1f} min", flush=True)
    model.eval(); probs = []
    with torch.no_grad():
        idx_all = np.arange(len(Xte)) if not a.dry else np.arange(min(len(Xte), 2000))
        for s in range(0, len(idx_all), 64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                probs.append(torch.sigmoid(model(batch(Xte, idx_all[s:s + 64])).float().squeeze(1)).cpu().numpy())
    p = np.concatenate(probs); kk = kte[idx_all]
    meta = tst.set_index("vid")
    v = N.video_table(kk, meta.loc[kk, "kind"].values, np.where(meta.loc[kk, "kind"].values == "real", "real", meta.loc[kk, "method"].values), p)
    extra = dict(condition=cond, n_train_videos=int(len(trn)), n_train_frames=int(len(Xtr)), n_removed=len(rm), n_overlap_in_subset=len(ov),
                 n_test_videos=int(len(v)), epochs=epochs, timm=timm.__version__, arch="legacy_xception (ImageNet)",
                 wall_min=round((time.time() - t0) / 60, 1), design=__doc__.split("Usage")[0].strip())
    aucs = N.write_run("O3", f"indata_{cond}", "xception_ft", sd, v, extra=extra, dry=a.dry)
    print("OK", spec, round(float(np.nanmean(list(aucs.values()))), 4))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--spec"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args(); OD.mkdir(parents=True, exist_ok=True)
    {"crops": cmd_crops, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()

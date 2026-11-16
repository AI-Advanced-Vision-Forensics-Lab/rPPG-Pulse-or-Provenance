#!/usr/bin/env python3
"""
q1_detect.py — Q1 analysis 3: existing Celeb-DF++ detectors applied to the reals and their self-reenactments.
Detectors (retrained deterministically exactly as P2 — the weights were not saved): family tf (trained on the TF C2 sample,
native) and cdf (Celeb-DF++ all categories, strict split); models: face CHROM, background CHROM, face green 1D ResNets and
clip_only; 5 seeds. Threshold = EER of each model's own test set. Scored: every Q version (real_full, a, a2, real_crop, b), using
the Q traces (Q/extract, window = mean) and CLIP features of the Q videos (c_lib.clip_frames 10-frame protocol, ViT-L/14,
mean embedding, as c_clip.py). Note: Q clips went through a different encode/resolution than the detectors' training data;
the real versions went through the same pipeline, so compare the fraction called fake across versions.
clip   extract CLIP features for all Q common videos → Q/clip/<version>/<key>.npy
run    {family, model, seed} → Q/detect/<family>_<model>_s<seed>.csv (per-video probability per version + the threshold)
summary → Q/q1_detectors.csv (fraction called fake per version, seed mean ± sd)
"""

import argparse
import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

import c_lib as C
import c_train as T
import fglib as L
import j3
import night_lib as N
import p2

Q = L.FG / "Q"
VERS = ["real_full", "a", "a2", "real_crop", "b"]


def cmd_clip(a):
    import clip
    model, prep = clip.load("ViT-L/14", device="cuda")
    s = pd.read_csv(Q / "q1_sample.csv")
    if a.dry: s = s.head(2)
    for v in VERS:
        od = Q / "clip" / v; od.mkdir(parents=True, exist_ok=True)
        for k in s.key:
            src, out = Q / "common" / v / f"{k}.mp4", od / f"{k}.npy"
            if out.exists() or not src.exists(): continue
            ims, st = C.clip_frames(str(src))
            if ims is None: continue
            with torch.no_grad():
                f = model.encode_image(torch.stack([prep(im) for im in ims]).cuda()).float().mean(0).cpu().numpy()
            np.save(out, f)
    print("clip done")


def q_trace_rows(v, sig):
    out = []
    for p in sorted((Q / "extract" / v).glob("*.npz")):
        z = np.load(p)
        if str(z["status"]) != "ok": continue
        for i in range(len(z["windows"])): out.append((str(z["key"]), T.zscore(z[sig][i].astype(np.float32))))
    return out


def cmd_run(a):
    spec = json.loads(a.spec); torch.set_num_threads(2); L.set_determinism()
    fam, mo, sd = spec["family"], spec["model"], spec["seed"]
    res = []
    if mo == "clip_only":
        d = p2.run_clip(fam, sd, a.dry)               # trains and scores own test set (+ P2 real sets, unused here)
        model = p2._LAST_CLIP_MODEL
        own = d[d.set == "own_test"]
        for v in VERS:
            ks = sorted(f.stem for f in (Q / "clip" / v).glob("*.npy"))
            if not ks: continue
            X = np.stack([np.load(Q / "clip" / v / f"{k}.npy").astype(np.float32).reshape(-1) for k in ks])
            res.append(pd.DataFrame(dict(key=ks, prob=p2.clip_predict(model, X), version=v)))
    else:
        if fam == "tf":
            rr = T.load_windows("native", mo); tr = [r for r in rr if r[3] == "train"]; te = [r for r in rr if r[3] == "test"]
        else:
            tr = j3.source_rows("cdf", mo)
            te = [r for r in j3.rows_of("native", mo) if r[3] == "test"]
            seen = {r[0] for r in te if r[1] == "real"}
            te += [r for r in j3.rows_of("f_native", mo) if r[3] == "test" and not (r[1] == "real" and r[0] in seen)]
        X = np.stack([r[5] for r in tr]).astype(np.float32); y = np.array([r[1] == "fake" for r in tr], np.float32)
        m = N.train_resnet(X, y, sd, epochs=1 if a.dry else 30)
        own = N.video_table(np.array([r[0] for r in te]), np.array([r[1] for r in te]), np.array([r[2] for r in te]),
                            N.predict_resnet(m, np.stack([r[5] for r in te]).astype(np.float32)))
        for v in VERS:
            res.append(p2.score_rows(m, q_trace_rows(v, mo)).assign(version=v))
    thr = N.eer_threshold(own.label.values, own.prob.values)
    R = pd.concat(res, ignore_index=True).assign(thr=thr, family=fam, model=mo, seed=sd)
    (Q / "detect").mkdir(parents=True, exist_ok=True)
    L.write_csv_atomic(Q / "detect" / f"{fam}_{mo}_s{sd}{'_dry' if a.dry else ''}.csv", R)
    print("OK", spec, R.assign(f=R.prob >= R.thr).groupby("version").f.mean().round(3).to_dict())


def cmd_summary(a):
    fs = [f for f in sorted((Q / "detect").glob("*_s*.csv")) if not f.name.endswith("_dry.csv")]
    R = pd.concat([pd.read_csv(f) for f in fs]); R["called_fake"] = R.prob >= R.thr
    per = R.groupby(["family", "model", "seed", "version"]).called_fake.mean().reset_index()
    out = per.groupby(["family", "model", "version"]).called_fake.agg(["mean", "std"]).reset_index()
    out["n_seeds"] = per.groupby(["family", "model", "version"]).size().values
    L.write_csv_atomic(Q / "q1_detectors.csv", out)
    print(out.pivot_table(index=["family", "model"], columns="version", values="mean").round(3).to_string())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--spec"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    {"clip": cmd_clip, "run": cmd_run, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()

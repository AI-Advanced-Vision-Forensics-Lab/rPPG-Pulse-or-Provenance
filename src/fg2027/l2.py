#!/usr/bin/env python3
"""
l2.py — L2: does the official-split overlap change results? (existing features only)

Data: the fg2027 feature cache (cache/celeb.npz: rPPG window W, lip DCT D, CLIP C; one row per window, CLIP repeated per
window, exactly the rows E1/E2/S0 use) + data/xception_features (ImageNet Xception, 2048-d per video, joined on the video stem).
Official split (L1, List_of_testing_videos.txt). Validation for early stopping = 15% of the official TRAINING videos drawn at
random (RandomState 2027, stratified by method/real) — the official protocol has no validation split; test items never used.
Protocols:
  gfeval   train: official-train Celeb-DF-v2 fakes + official-train reals (Celeb-real + YouTube-real)
           test : official-test fakes of the other 21 methods vs all official-test reals
  indata   train: official-train items of all 22 methods + official-train reals; test: all official-test items
Training variants (iii), same test set:
  full         as above
  rm_tf        remove training TF fakes whose source real video is an official-test real, and training Celeb-real videos
               that are the source of an official-test TF fake
  rm_fsfr      remove training FS/FR fakes whose identity pair (either order) occurs among official-test FS/FR fakes or whose
               base real video (idA_NNNN) is an official-test real, and training Celeb-real videos that are the base video
               of an official-test FS/FR fake
  rm_both      union of rm_tf and rm_fsfr
  (no removal for identity overlap alone: identity-disjoint results = S0 / E1 iddisj_strict / E2)
Models: clip_only (Fusion-B CLIP branch, fglib), xception_only (the Fusion-B Xception branch of run_xception_fusion.py used
alone: Linear 2048→256, ReLU, Dropout 0.3, L2-normalise, classifier 256→64→1 — the closest head to the existing Xception
baseline, which only exists inside the fusion models), rppg_dct (ConcatLip, Paper 2 concat). AdamW 1e-3 / 5e-4, batch 64,
weighted BCE, early stopping on pooled val video AUC (patience 5, max 30 epochs) — fglib.train_early_stop.
Outputs: C/raw/L2/<protocol>_<variant>/<model>/s<seed>.* (preds per test video; subset AUCs are computed in l_report.py)
"""

import argparse
import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import fglib as L
import night_lib as N

XDIR = L.DATA


class XceptionOnly(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.x_enc = nn.Sequential(nn.Linear(2048, 256), nn.ReLU(), nn.Dropout(dropout))
        self.weight_logits = nn.Linear(1, 1)
        self.classifier = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, w, d, c):
        h = F.normalize(self.x_enc(c), dim=-1)
        wts = F.softmax(self.weight_logits(torch.ones(w.size(0), 1, device=w.device)), dim=-1)
        return self.classifier(wts[:, :1] * h).squeeze(-1)


def official(meta):
    it = pd.read_csv(L.FG / "L" / "l1_items.csv", keep_default_na=False, dtype=str)
    it["cstem"] = [s if k == "real" else f"{m}__{s}" for s, k, m in zip(it.stem, it.kind, it.method)]
    return it.set_index("cstem")


def removal_sets(it):
    tr = it[it.split == "train"]
    def flag(col): return set(tr.index[tr[col].isin(["1.0", "True", "1"])])
    rm_tf = flag("tf_source_overlap") | flag("real_is_tf_source_of_other_split")
    rm_fsfr = flag("pair_overlap") | flag("base_overlap") | flag("real_is_fsfr_base_of_other_split")
    return {"full": set(), "rm_tf": rm_tf, "rm_fsfr": rm_fsfr, "rm_both": rm_tf | rm_fsfr}


XCACHE = L.FG / "L" / "xception_celeb.npz"     # one-file copy of data/xception_features (celeb), built once by --build-xcache


def build_xcache():
    man = pd.read_csv(XDIR / "xception_manifest.csv"); man = man[man.dataset == "celeb"]
    X = np.stack([np.load(XDIR / f).astype(np.float32).reshape(-1) for f in man.feature_path])
    tmp = XCACHE.with_name(XCACHE.name + ".tmp.npz"); np.savez(tmp, stems=man.video_id.values.astype(str), X=X); tmp.replace(XCACHE)
    print("xception cache", X.shape)


def xception_feats(stems):
    z = np.load(XCACHE); idx = {s: i for i, s in enumerate(z["stems"])}; X = z["X"]
    return {s: X[idx[s]] for s in stems}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--spec"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--build-xcache", action="store_true")
    a = ap.parse_args()
    if a.build_xcache: return build_xcache()
    spec = json.loads(a.spec)
    torch.set_num_threads(2); L.set_determinism()
    proto, variant, model_name, sd = spec["protocol"], spec["variant"], spec["model"], spec["seed"]
    meta, W, D, Cc = L.load_cache("celeb")
    it = official(meta)
    split = meta.stem.map(it.split)                         # train / test / NaN (not in the dataset listing)
    method = meta.method.values
    if proto == "gfeval":
        trmask = (split == "train") & ((meta.kind == "real") | (meta.method == "Celeb-DF-v2"))
        temask = (split == "test") & ((meta.kind == "real") | (meta.method != "Celeb-DF-v2"))
    else:
        trmask, temask = (split == "train"), (split == "test")
    rm = removal_sets(it)[variant]
    trmask = trmask & ~meta.stem.isin(rm)
    tr_stems = sorted(meta.stem[trmask].unique())
    grp = meta.drop_duplicates("stem").set_index("stem").method.reindex(tr_stems).fillna("real").values
    rs = np.random.RandomState(2027); val = set()
    for g in sorted(set(grp)):
        ss = [s for s, gg in zip(tr_stems, grp) if gg == g]
        val |= set(rs.choice(ss, size=max(1, int(round(0.15 * len(ss)))), replace=False)) if len(ss) > 1 else set()
    vamask = trmask & meta.stem.isin(val); trmask = trmask & ~meta.stem.isin(val)
    if a.dry:
        keep = set(meta.stem[trmask].drop_duplicates().sample(n=min(3000, int(trmask.sum())), random_state=0))
        trmask = trmask & meta.stem.isin(keep)
    C = Cc
    if model_name == "xception_only":
        need = meta.stem[trmask | vamask | temask].unique()
        xf = xception_feats(need)
        C = np.zeros((len(meta), 2048), np.float32)
        idx = np.where(trmask | vamask | temask)[0]
        C[idx] = np.stack([xf[s] for s in meta.stem.values[idx]])
    tr, sc = L.assemble(np.where(trmask)[0], W, D, C, meta)
    va, _ = L.assemble(np.where(vamask)[0], W, D, C, meta, sc)
    te, _ = L.assemble(np.where(temask)[0], W, D, C, meta, sc)
    L.seed_all(sd)
    model = (XceptionOnly() if model_name == "xception_only" else L.MODELS[model_name]()).to(L.DEVICE)
    model, info = L.train_early_stop(model, tr, va, sd, n_epochs=1 if a.dry else 30)
    p = torch.sigmoid(L.predict(model, te)).cpu().numpy()
    ti = np.where(temask)[0]
    v = N.video_table(meta.stem.values[ti], meta.kind.values[ti], np.where(meta.kind.values[ti] == "real", "real", method[ti]), p)
    extra = dict(l2_protocol=proto, l2_variant=variant, n_train_videos=int(meta.stem[trmask].nunique()),
                 n_val_videos=int(meta.stem[vamask].nunique()), n_test_videos=int(len(v)), n_removed_train_videos=int(len(rm & set(it.index[it.split == "train"]))),
                 selected_epoch=info.get("selected_epoch"), val_curve=info.get("curve"),
                 split="official List_of_testing_videos.txt; val = 15% of official-train videos per method (RandomState 2027)")
    aucs = N.write_run("L2", f"{proto}_{variant}", model_name, sd, v, extra=extra, dry=a.dry)
    print("OK", spec, round(float(np.nanmean(list(aucs.values()))), 4), "train videos", extra["n_train_videos"])


if __name__ == "__main__":
    main()

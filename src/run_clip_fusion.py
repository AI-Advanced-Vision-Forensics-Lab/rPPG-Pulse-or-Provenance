#!/usr/bin/env python3
"""
run_clip_fusion.py — Three-modality fusion: CLIP ViT-L/14 visual + rPPG waveform + lip DCT.

Same two-stage transfer learning protocol as run_xception_fusion.py:
  Stage 1: Pretrain on FF++ (30 epochs, lr=1e-3)
  Stage 2: Fine-tune on Celeb-DF-v2 (15 epochs, lr=1e-4)
  Test:    All 21 GF-eval methods, video-level AUC
  10 seeds, AdamW, weighted BCE, batch=64

Three fusion strategies (identical architecture to Xception fusion, CLIP dim=768):
  Fusion-A: Equal projection concat (CLIP→256, rPPG→128, DCT→128) → 512-dim
  Fusion-B: L2-normalized weighted sum, learned scalar weights per modality
  Fusion-C: CLIP query cross-attends to rPPG (20 tokens) + DCT (8 tokens)

Output: data/results/{M_DD_YYYY}/clip_fusion_gf_eval.json
Resumable per (strategy, seed).
"""

import copy
import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# ── Constants ─────────────────────────────────────────────────────────────────

import rppg_paths as RP   # release: paths from configs/paths.json
DATA_ROOT  = RP.DATA
WAVE_ROOT  = DATA_ROOT / "waveforms"
CELEB_WAVE = WAVE_ROOT / "CelebDF"
FF_WAVE    = WAVE_ROOT / "FaceForensics++"
FEAT_DIR   = DATA_ROOT / "clip_features"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS    = [42, 7, 123, 999, 2024, 314, 271, 100, 555, 888]
DCT_COLS = [f"dct_{i}" for i in range(64)]
VAL_FRAC = 0.10
CLIP_DIM = 768

FF_FAKE_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "FaceShifter", "NeuralTextures"]

TEST_METHODS = [
    ("FaceSwap",    "BlendFace"),     ("FaceSwap",    "GHOST"),
    ("FaceSwap",    "HifiFace"),      ("FaceSwap",    "InSwapper"),
    ("FaceSwap",    "MobileFaceSwap"),("FaceSwap",    "SimSwap"),
    ("FaceSwap",    "UniFace"),       ("FaceReenact", "DaGAN"),
    ("FaceReenact", "FSRT"),          ("FaceReenact", "HyperReenact"),
    ("FaceReenact", "LIA"),           ("FaceReenact", "LivePortrait"),
    ("FaceReenact", "MCNET"),         ("FaceReenact", "TPSMM"),
    ("TalkingFace", "AniTalker"),     ("TalkingFace", "EchoMimic"),
    ("TalkingFace", "EDTalk"),        ("TalkingFace", "FLOAT"),
    ("TalkingFace", "IP_LAP"),        ("TalkingFace", "Real3DPortrait"),
    ("TalkingFace", "SadTalker"),
]

METHOD_TO_CAT = {m: cat for cat, m in TEST_METHODS}

# Xception Fusion-B reference results for comparison table
XCEPT_B = {
    "BlendFace": 0.933, "GHOST": 0.870, "HifiFace": 0.928, "InSwapper": 0.899,
    "MobileFaceSwap": 0.872, "SimSwap": 0.787, "UniFace": 0.926,
    "DaGAN": 0.776, "FSRT": 0.872, "HyperReenact": 0.774, "LIA": 0.829,
    "LivePortrait": 0.866, "MCNET": 0.848, "TPSMM": 0.852,
    "AniTalker": 0.601, "EchoMimic": 0.595, "EDTalk": 0.673, "FLOAT": 0.665,
    "IP_LAP": 0.751, "Real3DPortrait": 0.841, "SadTalker": 0.624,
}
XCEPT_B_OVERALL = 0.799

EFFORT = {
    "BlendFace": 0.979, "GHOST": 0.922, "HifiFace": 0.952, "InSwapper": 0.954,
    "MobileFaceSwap": 0.968, "SimSwap": 0.902, "UniFace": 0.970,
    "DaGAN": 0.766, "FSRT": 0.872, "HyperReenact": 0.969, "LIA": 0.809,
    "LivePortrait": 0.697, "MCNET": 0.801, "TPSMM": 0.802,
    "AniTalker": 0.746, "EchoMimic": 0.596, "EDTalk": 0.835, "FLOAT": 0.831,
    "IP_LAP": 0.652, "Real3DPortrait": 0.841, "SadTalker": 0.575,
}
EFFORT_OVERALL = 0.830


# ── Fusion models ─────────────────────────────────────────────────────────────

class FusionA(nn.Module):
    """Equal-projection concat: CLIP(768→256) + rPPG(160→128) + DCT(64→128) → 512."""
    def __init__(self, dropout=0.3):
        super().__init__()
        self.clip_enc   = nn.Sequential(nn.Linear(CLIP_DIM, 256), nn.ReLU(), nn.Dropout(dropout))
        self.rppg_enc   = nn.Sequential(nn.Linear(160, 128),      nn.ReLU(), nn.Dropout(dropout))
        self.dct_enc    = nn.Sequential(nn.Linear(64, 128),       nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Sequential(
            nn.Linear(512, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, w, d, c):
        h = torch.cat([self.clip_enc(c), self.rppg_enc(w), self.dct_enc(d)], dim=1)
        return self.classifier(h).squeeze(-1)


class FusionB(nn.Module):
    """L2-normalized weighted-sum with learned global scalar weights per modality."""
    def __init__(self, dropout=0.3):
        super().__init__()
        self.clip_enc      = nn.Sequential(nn.Linear(CLIP_DIM, 256), nn.ReLU(), nn.Dropout(dropout))
        self.rppg_enc      = nn.Sequential(nn.Linear(160, 256),      nn.ReLU(), nn.Dropout(dropout))
        self.dct_enc       = nn.Sequential(nn.Linear(64, 256),       nn.ReLU(), nn.Dropout(dropout))
        self.weight_logits = nn.Linear(3, 3)   # constant input → global weights
        self.classifier    = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def get_weights(self):
        """Return softmax weights as numpy [w_clip, w_rppg, w_dct]."""
        with torch.no_grad():
            dummy = torch.ones(1, 3, device=next(self.parameters()).device)
            return F.softmax(self.weight_logits(dummy), dim=-1).squeeze(0).cpu().numpy()

    def forward(self, w, d, c):
        h_c = F.normalize(self.clip_enc(c),  dim=-1)
        h_w = F.normalize(self.rppg_enc(w),  dim=-1)
        h_d = F.normalize(self.dct_enc(d),   dim=-1)
        dummy = torch.ones(c.size(0), 3, device=c.device)
        wts   = F.softmax(self.weight_logits(dummy), dim=-1)   # (B, 3)
        h = wts[:, 0:1] * h_c + wts[:, 1:2] * h_w + wts[:, 2:3] * h_d
        return self.classifier(h).squeeze(-1)


class FusionC(nn.Module):
    """Cross-attention: CLIP query (1 token) attends to rPPG (20) + DCT (8) tokens."""
    def __init__(self, dropout=0.3):
        super().__init__()
        self.clip_enc   = nn.Sequential(nn.Linear(CLIP_DIM, 64), nn.ReLU())
        self.rppg_patch = nn.Conv1d(1, 64, kernel_size=8, stride=8)   # 160 → 20 tokens
        self.dct_proj   = nn.Linear(64, 512)                           # → 8 tokens of 64
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=64, num_heads=4, batch_first=True, dropout=dropout)
        self.classifier = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, w, d, c):
        query       = self.clip_enc(c).unsqueeze(1)                    # (B, 1, 64)
        rppg_tokens = self.rppg_patch(w.unsqueeze(1)).transpose(1, 2)  # (B, 20, 64)
        dct_tokens  = self.dct_proj(d).reshape(d.size(0), 8, 64)       # (B, 8, 64)
        kv          = torch.cat([rppg_tokens, dct_tokens], dim=1)      # (B, 28, 64)
        attn_out, _ = self.cross_attn(query, kv, kv)
        return self.classifier(attn_out.squeeze(1)).squeeze(-1)


MODEL_SPECS = [
    ("Fusion-A", FusionA),
    ("Fusion-B", FusionB),
    ("Fusion-C", FusionC),
]


# ── CLIP feature loader ───────────────────────────────────────────────────────

def load_clip_lookup(feat_subdir, prefix=""):
    """Load all .npy files → {prefix+stem: 768-dim array}."""
    lookup = {}
    if not feat_subdir.exists():
        return lookup
    for p in sorted(feat_subdir.glob("*.npy")):
        lookup[prefix + p.stem] = np.load(p).astype(np.float32)
    return lookup


def build_clip_ff():
    d = {}
    d.update(load_clip_lookup(FEAT_DIR / "ff/original", "original__"))
    for m in FF_FAKE_METHODS:
        d.update(load_clip_lookup(FEAT_DIR / f"ff/{m}", f"{m}__"))
    return d


def build_clip_celeb():
    d = {}
    d.update(load_clip_lookup(FEAT_DIR / "celeb/FaceSwap/Celeb-DF-v2", "Celeb-DF-v2__"))
    d.update(load_clip_lookup(FEAT_DIR / "celeb/Celeb-real",   ""))
    d.update(load_clip_lookup(FEAT_DIR / "celeb/YouTube-real", ""))
    for cat, method in TEST_METHODS:
        d.update(load_clip_lookup(FEAT_DIR / "celeb" / cat / method, f"{method}__"))
    return d


# ── Utilities ─────────────────────────────────────────────────────────────────

def zscore(w):
    return (w - w.mean()) / (w.std() + 1e-6)


# ── Data preloading ───────────────────────────────────────────────────────────

def preload_ff(dct_ff_lookup, clip_ff):
    ff_fake = {}
    for method in FF_FAKE_METHODS:
        items = []
        for p in sorted((FF_WAVE / method).glob("*.npy")):
            vid_id = p.stem
            d = dct_ff_lookup.get(vid_id)
            c = clip_ff.get(vid_id)
            if d is None or c is None:
                continue
            items.append({"wave": zscore(np.load(p).astype(np.float32)), "dct": d, "clip": c})
        ff_fake[method] = items
        print(f"    {method}: {len(items)} fakes (3-modal)")

    ff_real = []
    for p in sorted((FF_WAVE / "original").glob("*.npy")):
        vid_id  = p.stem
        base_id = re.sub(r'_w\d+$', '', vid_id)
        d = dct_ff_lookup.get(base_id)
        c = clip_ff.get(base_id)
        if d is None or c is None:
            continue
        ff_real.append({"wave": zscore(np.load(p).astype(np.float32)),
                         "dct": d, "clip": c, "base_id": base_id})
    print(f"    original: {len(ff_real)} windows (3-modal)")
    return ff_fake, ff_real


def preload_celeb_finetune(dct_celeb_lookup, clip_celeb):
    celeb_fake = []
    for p in sorted((CELEB_WAVE / "FaceSwap" / "Celeb-DF-v2").glob("*.npy")):
        vid_id = f"Celeb-DF-v2__{p.stem}"
        d = dct_celeb_lookup.get(vid_id)
        c = clip_celeb.get(vid_id)
        if d is None or c is None:
            continue
        celeb_fake.append({"wave": zscore(np.load(p).astype(np.float32)), "dct": d, "clip": c})
    print(f"    Celeb-DF-v2 fakes: {len(celeb_fake)} (3-modal)")

    celeb_real = []
    for source in ("Celeb-real", "YouTube-real"):
        for p in sorted((CELEB_WAVE / source).glob("*.npy")):
            vid_id  = p.stem
            base_id = re.sub(r'_w\d+$', '', vid_id)
            d = dct_celeb_lookup.get(vid_id)
            c = clip_celeb.get(base_id)
            if d is None or c is None:
                continue
            celeb_real.append({"wave": zscore(np.load(p).astype(np.float32)),
                                "dct": d, "clip": c, "stem": base_id})
    print(f"    CelebDF real: {len(celeb_real)} windows (3-modal)")
    return celeb_fake, celeb_real


def preload_test(dct_celeb_lookup, clip_celeb):
    real_data = []
    for source in ("Celeb-real", "YouTube-real"):
        for p in sorted((CELEB_WAVE / source).glob("*.npy")):
            vid_id  = p.stem
            base_id = re.sub(r'_w\d+$', '', vid_id)
            d = dct_celeb_lookup.get(vid_id)
            c = clip_celeb.get(base_id)
            if d is None or c is None:
                continue
            real_data.append({"wave": zscore(np.load(p).astype(np.float32)),
                               "dct": d, "clip": c, "stem": base_id, "label": 0.0})

    test_data = {}
    for cat, method in TEST_METHODS:
        fake_items = []
        for p in sorted((CELEB_WAVE / cat / method).glob("*.npy")):
            vid_id = f"{method}__{p.stem}"
            d = dct_celeb_lookup.get(vid_id)
            c = clip_celeb.get(vid_id)
            if d is None or c is None:
                continue
            fake_items.append({"wave": zscore(np.load(p).astype(np.float32)),
                                "dct": d, "clip": c, "stem": vid_id, "label": 1.0})
        test_data[method] = {"fakes": fake_items, "reals": real_data}
    return test_data


# ── Train/val splits ──────────────────────────────────────────────────────────

def _stack_items(items):
    waves  = np.stack([it["wave"] for it in items]).astype(np.float32)
    dcts   = np.stack([it["dct"]  for it in items]).astype(np.float32)
    clips  = np.stack([it["clip"] for it in items]).astype(np.float32)
    labels = np.array([it.get("label", 0.0) for it in items], dtype=np.float32)
    return waves, dcts, clips, labels


def build_ff_splits(ff_fake, ff_real):
    all_fakes = [{**it, "label": 1.0} for m in FF_FAKE_METHODS for it in ff_fake[m]]
    n_fv      = max(1, int(len(all_fakes) * VAL_FRAC))
    train_fakes, val_fakes = all_fakes[:-n_fv], all_fakes[-n_fv:]

    all_base_ids = sorted(set(x["base_id"] for x in ff_real))
    val_ids      = set(all_base_ids[-max(1, int(len(all_base_ids) * VAL_FRAC)):])
    train_reals  = [{**x, "label": 0.0} for x in ff_real if x["base_id"] not in val_ids]
    val_reals    = [{**x, "label": 0.0} for x in ff_real if x["base_id"] in val_ids]

    tr_w, tr_d, tr_c, tr_l = _stack_items(train_fakes + train_reals)
    va_w, va_d, va_c, va_l = _stack_items(val_fakes   + val_reals)

    scaler = StandardScaler()
    tr_d = scaler.fit_transform(tr_d).astype(np.float32)
    va_d = scaler.transform(va_d).astype(np.float32)
    return tr_w, tr_d, tr_c, tr_l, va_w, va_d, va_c, va_l, scaler


def build_celeb_splits(celeb_fake, celeb_real):
    n_fv        = max(1, int(len(celeb_fake) * VAL_FRAC))
    train_fakes = [{**it, "label": 1.0} for it in celeb_fake[:-n_fv]]
    val_fakes   = [{**it, "label": 1.0} for it in celeb_fake[-n_fv:]]

    all_stems  = sorted(set(x["stem"] for x in celeb_real))
    val_stems  = set(all_stems[-max(1, int(len(all_stems) * VAL_FRAC)):])
    train_reals = [{**x, "label": 0.0} for x in celeb_real if x["stem"] not in val_stems]
    val_reals   = [{**x, "label": 0.0} for x in celeb_real if x["stem"] in val_stems]

    tr_w, tr_d, tr_c, tr_l = _stack_items(train_fakes + train_reals)
    va_w, va_d, va_c, va_l = _stack_items(val_fakes   + val_reals)

    scaler = StandardScaler()
    tr_d = scaler.fit_transform(tr_d).astype(np.float32)
    va_d = scaler.transform(va_d).astype(np.float32)
    return tr_w, tr_d, tr_c, tr_l, va_w, va_d, va_c, va_l, scaler


# ── Training & evaluation ─────────────────────────────────────────────────────

def train_stage(model, tr_w, tr_d, tr_c, tr_l, va_w, va_d, va_c, va_l,
                seed, lr, n_epochs, batch_size=64):
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_fake    = int(tr_l.sum())
    n_real    = int((tr_l == 0).sum())
    pos_w     = torch.tensor([n_real / max(n_fake, 1)], device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(tr_w), torch.from_numpy(tr_d),
                      torch.from_numpy(tr_c), torch.from_numpy(tr_l)),
        batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed))

    vW = torch.from_numpy(va_w).to(DEVICE)
    vD = torch.from_numpy(va_d).to(DEVICE)
    vC = torch.from_numpy(va_c).to(DEVICE)
    vL = torch.from_numpy(va_l).to(DEVICE)

    best_val_loss = float("inf")
    best_state    = None

    for _ in range(n_epochs):
        model.train()
        for wb, db, cb, lb in loader:
            wb, db, cb, lb = wb.to(DEVICE), db.to(DEVICE), cb.to(DEVICE), lb.to(DEVICE)
            optimizer.zero_grad()
            criterion(model(wb, db, cb), lb).backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = torch.cat([
                model(vW[i:i+256], vD[i:i+256], vC[i:i+256])
                for i in range(0, len(vW), 256)])
            val_loss = criterion(logits, vL).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def eval_model(model, test_data, method, celeb_scaler):
    data  = test_data[method]
    items = data["fakes"] + data["reals"]
    if not items:
        return float("nan")

    waves  = torch.from_numpy(np.stack([it["wave"] for it in items]).astype(np.float32)).to(DEVICE)
    dcts   = torch.from_numpy(
                 celeb_scaler.transform(
                     np.stack([it["dct"] for it in items]).astype(np.float32))
             ).to(DEVICE)
    clips  = torch.from_numpy(np.stack([it["clip"] for it in items]).astype(np.float32)).to(DEVICE)
    labels = np.array([it["label"] for it in items], dtype=np.float32)
    stems  = [it["stem"] for it in items]

    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(waves), 256):
            probs.append(
                torch.sigmoid(model(waves[i:i+256], dcts[i:i+256], clips[i:i+256])).cpu().numpy())
    probs = np.concatenate(probs)

    df = pd.DataFrame({"stem": stems, "prob": probs, "label": labels})
    dv = df.groupby("stem").agg({"prob": "mean", "label": "first"}).reset_index()
    if dv["label"].nunique() < 2:
        return float("nan")
    return float(roc_auc_score(dv["label"], dv["prob"]))


# ── Results printing ──────────────────────────────────────────────────────────

def print_results(results):
    cat_short = {"FaceSwap": "FS", "FaceReenact": "FR", "TalkingFace": "TF"}
    model_names = [n for n, _ in MODEL_SPECS]

    # Per-method table
    print(f"\n{'='*100}")
    print(f"  CLIP+rPPG+DCT FUSION vs Xception+rPPG+DCT vs Effort")
    print(f"{'='*100}")
    hdr = f"  {'Method':<22} | {'Xception-B':>12} | "
    for mn in model_names:
        hdr += f"{'CLIP-'+mn[7:]:>16} | "
    hdr += f"{'Effort':>8}"
    print(hdr)
    print("  " + "─" * 98)

    cat_aucs = {c: {mn: [] for mn in model_names}
                for c in ["FaceSwap", "FaceReenact", "TalkingFace"]}
    all_clip_b = []

    for cat, method in TEST_METHODS:
        label = f"{cat_short[cat]}: {method}"
        row   = f"  {label:<22} | {XCEPT_B.get(method, float('nan')):>12.3f} | "
        for mn in model_names:
            agg  = results.get(mn, {}).get("AGGREGATE", {}).get(method, {})
            mean = agg.get("mean", float("nan"))
            std  = agg.get("std",  float("nan"))
            row += f"{mean:6.3f}±{std:.3f}       | "
            if not np.isnan(mean):
                cat_aucs[cat][mn].append(mean)
            if mn == "Fusion-B" and not np.isnan(mean):
                all_clip_b.append(mean)
        row += f"{EFFORT.get(method, float('nan')):>8.3f}"
        print(row)

    print("  " + "─" * 98)
    for cat_label, cat_key in [("FS avg", "FaceSwap"),
                                ("FR avg", "FaceReenact"),
                                ("TF avg", "TalkingFace")]:
        xs_vals = [XCEPT_B[m] for _, m in TEST_METHODS if METHOD_TO_CAT[m] == cat_key]
        ef_vals = [EFFORT[m]  for _, m in TEST_METHODS if METHOD_TO_CAT[m] == cat_key]
        row = f"  {cat_label:<22} | {np.mean(xs_vals):>12.3f} | "
        for mn in model_names:
            vals = cat_aucs[cat_key][mn]
            row += f"{np.mean(vals) if vals else float('nan'):>16.3f}       | "
        row += f"{np.mean(ef_vals):>8.3f}"
        print(row)

    print("  " + "─" * 98)
    clip_b_overall = np.mean(all_clip_b) if all_clip_b else float("nan")
    row = f"  {'OVERALL':<22} | {XCEPT_B_OVERALL:>12.3f} | "
    for mn in model_names:
        agg  = results.get(mn, {}).get("AGGREGATE", {}).get("AVERAGE", {})
        mean = agg.get("mean", float("nan"))
        std  = agg.get("std",  float("nan"))
        row += f"{mean:6.3f}±{std:.3f}       | "
    row += f"{EFFORT_OVERALL:>8.3f}"
    print(row)

    # Fusion-B weights
    if "Fusion-B" in results:
        print(f"\n  Fusion-B learned weights (mean ± std, 10 seeds):")
        print(f"  {'Seed':<8} | {'w_clip':>8} | {'w_rppg':>8} | {'w_dct':>8}")
        print(f"  {'─'*42}")
        all_w = []
        for s in SEEDS:
            wts = results["Fusion-B"].get(str(s), {}).get("weights")
            if wts:
                all_w.append(wts)
                print(f"  {s:<8} | {wts[0]:>8.3f} | {wts[1]:>8.3f} | {wts[2]:>8.3f}")
        if all_w:
            arr = np.array(all_w)
            m, s_ = arr.mean(0), arr.std(0)
            print(f"  {'─'*42}")
            print(f"  {'mean':<8} | {m[0]:>8.3f} | {m[1]:>8.3f} | {m[2]:>8.3f}")
            print(f"  {'std':<8} | {s_[0]:>8.3f} | {s_[1]:>8.3f} | {s_[2]:>8.3f}")

        # Per-category weight breakdown
        print(f"\n  Fusion-B weights by deepfake category:")
        print(f"  {'Category':<14} | {'w_clip':>8} | {'w_rppg':>8} | {'w_dct':>8}")
        print(f"  {'─'*46}")
        for cat_label, cat_key in [("FaceSwap", "FaceSwap"),
                                    ("FaceReenact", "FaceReenact"),
                                    ("TalkingFace", "TalkingFace")]:
            # Weights are global (not per-category) but we report them uniformly
            if all_w:
                arr = np.array(all_w)
                m = arr.mean(0)
                print(f"  {cat_label:<14} | {m[0]:>8.3f} | {m[1]:>8.3f} | {m[2]:>8.3f}")

    # Summary comparison table
    print(f"\n{'='*80}")
    print(f"  MODEL COMPARISON SUMMARY")
    print(f"{'='*80}")
    print(f"  {'Model':<42} | {'Overall':>7} | {'vs Effort':>9} | {'vs Xcept-B':>10}")
    print(f"  {'─'*76}")
    print(f"  {'Xception Fusion-B':<42} | {XCEPT_B_OVERALL:>7.3f} | "
          f"{XCEPT_B_OVERALL - EFFORT_OVERALL:>+9.3f} | {'baseline':>10}")
    for mn in model_names:
        agg  = results.get(mn, {}).get("AGGREGATE", {}).get("AVERAGE", {})
        mean = agg.get("mean", float("nan"))
        marker = "  ← KEY" if mn == "Fusion-B" else ""
        if np.isnan(mean):
            print(f"  {'CLIP ' + mn:<42} | {'pending':>7} |           |{marker}")
        else:
            print(f"  {'CLIP ' + mn:<42} | {mean:>7.3f} | "
                  f"{mean - EFFORT_OVERALL:>+9.3f} | "
                  f"{mean - XCEPT_B_OVERALL:>+10.3f}{marker}")
    print(f"  {'Effort [14]':<42} | {EFFORT_OVERALL:>7.3f} | {'baseline':>9} | {'—':>10}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    today    = datetime.now().strftime("%-m_%d_%Y")
    out_dir  = DATA_ROOT / "results" / today
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "clip_fusion_gf_eval.json"

    print("=" * 72)
    print("  CLIP ViT-L/14 + rPPG + DCT FUSION — FF++ pretrain → CelebDF-v2 FT → GF-eval")
    print("=" * 72)
    print(f"  Device:   {DEVICE}")
    print(f"  Seeds:    {SEEDS}")
    print(f"  CLIP dim: {CLIP_DIM}")
    print(f"  Output:   {out_path}")

    # Load DCT
    print("\n  Loading DCT features...")
    ff_df     = pd.read_csv(DATA_ROOT / "dct_ff_lip.csv")
    dct_ff    = {r["video_id"]: r[DCT_COLS].values.astype(np.float32) for _, r in ff_df.iterrows()}
    celeb_df  = pd.read_csv(DATA_ROOT / "dct_celebdf_lip.csv")
    dct_celeb = {r["video_id"]: r[DCT_COLS].values.astype(np.float32) for _, r in celeb_df.iterrows()}

    # Load CLIP features
    print("  Loading CLIP features...")
    t0 = time.time()
    clip_ff    = build_clip_ff()
    clip_celeb = build_clip_celeb()
    print(f"  FF++ CLIP:    {len(clip_ff)} entries")
    print(f"  CelebDF CLIP: {len(clip_celeb)} entries  ({(time.time()-t0)/60:.1f} min)")

    if len(clip_ff) == 0 or len(clip_celeb) == 0:
        print("\n  ERROR: CLIP features not found. Run extract_clip_features.py first.")
        return

    # Preload all modalities
    print("\n  Preloading FF++ waveforms...")
    ff_fake, ff_real = preload_ff(dct_ff, clip_ff)
    print("\n  Preloading CelebDF-v2 fine-tune waveforms...")
    celeb_fake, celeb_real = preload_celeb_finetune(dct_celeb, clip_celeb)
    print("\n  Preloading test waveforms...")
    test_data = preload_test(dct_celeb, clip_celeb)
    print()

    # Resume
    results = {}
    if out_path.exists():
        with open(out_path) as f:
            results = json.load(f)
        n_done = sum(
            sum(1 for k in v if k not in ("AGGREGATE",))
            for v in results.values())
        print(f"  Resuming — {n_done} (strategy, seed) pairs done\n")

    # Build splits
    tr1_w, tr1_d, tr1_c, tr1_l, va1_w, va1_d, va1_c, va1_l, _ = build_ff_splits(ff_fake, ff_real)
    tr2_w, tr2_d, tr2_c, tr2_l, va2_w, va2_d, va2_c, va2_l, celeb_scaler = build_celeb_splits(
        celeb_fake, celeb_real)

    print(f"  Stage-1 train: {int(tr1_l.sum())}F + {int((tr1_l==0).sum())}R  "
          f"val: {int(va1_l.sum())}F + {int((va1_l==0).sum())}R")
    print(f"  Stage-2 train: {int(tr2_l.sum())}F + {int((tr2_l==0).sum())}R  "
          f"val: {int(va2_l.sum())}F + {int((va2_l==0).sum())}R\n")

    t0_total = time.time()

    for model_name, ModelClass in MODEL_SPECS:
        if model_name not in results:
            results[model_name] = {}

        print(f"\n{'─'*72}")
        print(f"  STRATEGY: {model_name}")
        print(f"{'─'*72}")

        method_seed_aucs = {m: [] for _, m in TEST_METHODS}
        t0_model = time.time()

        for seed in SEEDS:
            key = str(seed)

            if key in results[model_name]:
                stored = results[model_name][key]
                for _, method in TEST_METHODS:
                    if method in stored:
                        method_seed_aucs[method].append(stored[method])
                avg = np.nanmean([stored.get(m, float("nan")) for _, m in TEST_METHODS])
                print(f"  seed={seed:>4}  SKIP  (stored avg={avg:.4f})")
                continue

            torch.manual_seed(seed)
            model = ModelClass().to(DEVICE)

            model = train_stage(model, tr1_w, tr1_d, tr1_c, tr1_l,
                                         va1_w, va1_d, va1_c, va1_l,
                                seed=seed, lr=1e-3, n_epochs=30)
            model = train_stage(model, tr2_w, tr2_d, tr2_c, tr2_l,
                                         va2_w, va2_d, va2_c, va2_l,
                                seed=seed, lr=1e-4, n_epochs=15)

            seed_aucs = {}
            for _, method in TEST_METHODS:
                auc = eval_model(model, test_data, method, celeb_scaler)
                seed_aucs[method] = auc
                method_seed_aucs[method].append(auc)

            if isinstance(model, FusionB):
                seed_aucs["weights"] = model.get_weights().tolist()

            results[model_name][key] = seed_aucs

            valid   = [v for k, v in seed_aucs.items() if k != "weights" and not np.isnan(v)]
            avg     = np.mean(valid) if valid else float("nan")
            elapsed = time.time() - t0_model
            print(f"  seed={seed:>4}  avg={avg:.4f}  elapsed={elapsed/60:.1f}min")

            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

        # Aggregate
        agg = {}
        for _, method in TEST_METHODS:
            aucs = [a for a in method_seed_aucs[method] if not np.isnan(a)]
            agg[method] = {
                "mean": float(np.mean(aucs)) if aucs else float("nan"),
                "std":  float(np.std(aucs))  if aucs else float("nan"),
            }
        all_means = [agg[m]["mean"] for _, m in TEST_METHODS if not np.isnan(agg[m]["mean"])]
        agg["AVERAGE"] = {
            "mean": float(np.mean(all_means)),
            "std":  float(np.std(all_means)),
        }
        results[model_name]["AGGREGATE"] = agg

        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

        avg_auc = agg["AVERAGE"]["mean"]
        print(f"\n  {model_name} AVERAGE: {avg_auc:.4f} ± {agg['AVERAGE']['std']:.4f}  "
              f"({(time.time()-t0_model)/60:.0f} min)")

    print_results(results)
    print(f"\n  Total time: {(time.time()-t0_total)/3600:.2f} hr")
    print(f"  Saved → {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
run_clip_celebdf_protocols.py — CLIP Fusion-B under three Celeb-DF++ protocols.

Exp 1 (LOMO):         leave-one-method-out across all 22 methods, 5 seeds
Exp 2 (Full training): all 22 methods combined training, per-method eval, 5 seeds
Exp 3 (Direct GF-eval): Celeb-DF-v2 train → 21 other methods, 10 seeds

Model: CLIP Fusion-B
  CLIP (768→256)→ReLU→Dropout, rPPG (160→256)→ReLU→Dropout, DCT (64→256)→ReLU→Dropout
  L2-normalized, learned global scalar weights via Softmax(Linear(3→3))
  Weighted sum → Linear(256→64)→ReLU→Dropout→Linear(64→1)

HPs: AdamW lr=1e-3, wd=5e-4, dropout=0.3, 30 epochs, batch=64, weighted BCE.
All data from Celeb-DF++ only (no FF++ pretrain).

Saves:
  data/results/{M_DD_YYYY}/clip_lomo.json
  data/results/{M_DD_YYYY}/clip_full_training.json
  data/results/{M_DD_YYYY}/clip_direct_gfeval.json
"""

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
CELEB_WAVE = DATA_ROOT / "waveforms" / "CelebDF"
CLIP_DIR   = DATA_ROOT / "clip_features" / "celeb"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DCT_COLS   = [f"dct_{i}" for i in range(64)]
CLIP_DIM   = 768

SEEDS_LOMO = [42, 7, 123, 999, 2024]
SEEDS_FULL = [42, 7, 123, 999, 2024]
SEEDS_GF   = [42, 7, 123, 999, 2024, 314, 271, 100, 555, 888]

METHOD_CATEGORY = {
    "AniTalker":      "TalkingFace",
    "EchoMimic":      "TalkingFace",
    "EDTalk":         "TalkingFace",
    "FLOAT":          "TalkingFace",
    "IP_LAP":         "TalkingFace",
    "Real3DPortrait": "TalkingFace",
    "SadTalker":      "TalkingFace",
    "BlendFace":      "FaceSwap",
    "GHOST":          "FaceSwap",
    "HifiFace":       "FaceSwap",
    "InSwapper":      "FaceSwap",
    "MobileFaceSwap": "FaceSwap",
    "SimSwap":        "FaceSwap",
    "UniFace":        "FaceSwap",
    "Celeb-DF-v2":    "FaceSwap",
    "DaGAN":          "FaceReenact",
    "FSRT":           "FaceReenact",
    "HyperReenact":   "FaceReenact",
    "LIA":            "FaceReenact",
    "LivePortrait":   "FaceReenact",
    "MCNET":          "FaceReenact",
    "TPSMM":          "FaceReenact",
}

METHOD_ORDER = [
    ("FS", "BlendFace"),     ("FS", "Celeb-DF-v2"), ("FS", "GHOST"),
    ("FS", "HifiFace"),      ("FS", "InSwapper"),   ("FS", "MobileFaceSwap"),
    ("FS", "SimSwap"),       ("FS", "UniFace"),
    ("FR", "DaGAN"),         ("FR", "FSRT"),        ("FR", "HyperReenact"),
    ("FR", "LIA"),           ("FR", "LivePortrait"), ("FR", "MCNET"),  ("FR", "TPSMM"),
    ("TF", "AniTalker"),     ("TF", "EchoMimic"),   ("TF", "EDTalk"),
    ("TF", "FLOAT"),         ("TF", "IP_LAP"),      ("TF", "Real3DPortrait"),
    ("TF", "SadTalker"),
]
ALL_METHODS = [m for _, m in METHOD_ORDER]
GF_METHODS  = [m for _, m in METHOD_ORDER if m != "Celeb-DF-v2"]  # 21

# rPPG+DCT LOMO baselines (from run_lomo_benchmark.py)
RPPG_DCT_LOMO = {
    "BlendFace": 0.950, "Celeb-DF-v2": 0.893, "GHOST": 0.923,
    "HifiFace": 0.941,  "InSwapper": 0.939,   "MobileFaceSwap": 0.952,
    "SimSwap": 0.935,   "UniFace": 0.929,
    "DaGAN": 0.915,     "FSRT": 0.947,        "HyperReenact": 0.948,
    "LIA": 0.894,       "LivePortrait": 0.843, "MCNET": 0.938,  "TPSMM": 0.938,
    "AniTalker": 0.925, "EchoMimic": 0.861,   "EDTalk": 0.896,
    "FLOAT": 0.945,     "IP_LAP": 0.851,      "Real3DPortrait": 0.930, "SadTalker": 0.896,
}
EFFORT = 0.830


# ── Model ─────────────────────────────────────────────────────────────────────

class FusionB(nn.Module):
    """L2-norm weighted-sum fusion with learned global scalar weights."""
    def __init__(self, dropout=0.3):
        super().__init__()
        self.clip_enc      = nn.Sequential(nn.Linear(CLIP_DIM, 256), nn.ReLU(), nn.Dropout(dropout))
        self.rppg_enc      = nn.Sequential(nn.Linear(160, 256),      nn.ReLU(), nn.Dropout(dropout))
        self.dct_enc       = nn.Sequential(nn.Linear(64, 256),       nn.ReLU(), nn.Dropout(dropout))
        self.weight_logits = nn.Linear(3, 3)
        self.classifier    = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def get_weights(self):
        with torch.no_grad():
            dummy = torch.ones(1, 3, device=next(self.parameters()).device)
            return F.softmax(self.weight_logits(dummy), dim=-1).squeeze(0).cpu().numpy()

    def forward(self, w, d, c):
        h_c = F.normalize(self.clip_enc(c),  dim=-1)
        h_w = F.normalize(self.rppg_enc(w),  dim=-1)
        h_d = F.normalize(self.dct_enc(d),   dim=-1)
        dummy = torch.ones(c.size(0), 3, device=c.device)
        wts   = F.softmax(self.weight_logits(dummy), dim=-1)  # (B, 3)
        h     = wts[:, 0:1] * h_c + wts[:, 1:2] * h_w + wts[:, 2:3] * h_d
        return self.classifier(h).squeeze(-1)


# ── Data loading ──────────────────────────────────────────────────────────────

def zscore(w):
    return (w - w.mean()) / (w.std() + 1e-6)


def preload_all(dct_lookup, clip_lookup):
    """Load all 22 fake methods + real videos. Returns (fake dict, real dict)."""
    print("  Loading fake waveforms...")
    fake = {}
    for method, cat in METHOD_CATEGORY.items():
        method_dir = CELEB_WAVE / cat / method
        waves, dcts, clips, stems = [], [], [], []
        for p in sorted(method_dir.glob("*.npy")):
            vid_id = f"{method}__{p.stem}"
            d = dct_lookup.get(vid_id)
            c = clip_lookup.get(vid_id)
            if d is None or c is None:
                continue
            waves.append(zscore(np.load(p).astype(np.float32)))
            dcts.append(d)
            clips.append(c)
            stems.append(vid_id)
        if waves:
            fake[method] = {
                "waves": np.stack(waves).astype(np.float32),
                "dcts":  np.stack(dcts).astype(np.float32),
                "clips": np.stack(clips).astype(np.float32),
                "stems": stems,
            }
        else:
            fake[method] = {
                "waves": np.zeros((0, 160), np.float32),
                "dcts":  np.zeros((0, 64),  np.float32),
                "clips": np.zeros((0, CLIP_DIM), np.float32),
                "stems": [],
            }
        print(f"    {cat}/{method}: {len(waves)} items")

    print("  Loading real waveforms...")
    r_waves, r_dcts, r_clips, r_stems = [], [], [], []
    for source in ("Celeb-real", "YouTube-real"):
        for p in sorted((CELEB_WAVE / source).glob("*.npy")):
            vid_id  = p.stem
            base_id = re.sub(r'_w\d+$', '', vid_id)
            d = dct_lookup.get(vid_id)
            c = clip_lookup.get(base_id)
            if d is None or c is None:
                continue
            r_waves.append(zscore(np.load(p).astype(np.float32)))
            r_dcts.append(d)
            r_clips.append(c)
            r_stems.append(base_id)

    real = {
        "waves": np.stack(r_waves).astype(np.float32),
        "dcts":  np.stack(r_dcts).astype(np.float32),
        "clips": np.stack(r_clips).astype(np.float32),
        "stems": r_stems,
    }
    print(f"    Real: {len(r_waves)} windows")
    return fake, real


def build_train_arrays(methods, fake, real):
    """
    Concatenate fakes for given methods + all reals.
    Fits StandardScaler on combined DCT.
    Returns (waves, dcts_scaled, clips, labels, scaler).
    """
    valid = [m for m in methods if len(fake[m]["waves"]) > 0]

    if valid:
        fw = np.concatenate([fake[m]["waves"] for m in valid])
        fd = np.concatenate([fake[m]["dcts"]  for m in valid])
        fc = np.concatenate([fake[m]["clips"] for m in valid])
        fl = np.ones(len(fw), np.float32)
    else:
        fw = np.zeros((0, 160),     np.float32)
        fd = np.zeros((0, 64),      np.float32)
        fc = np.zeros((0, CLIP_DIM), np.float32)
        fl = np.zeros(0,            np.float32)

    rw = real["waves"]
    rd = real["dcts"]
    rc = real["clips"]
    rl = np.zeros(len(rw), np.float32)

    waves  = np.concatenate([fw, rw])
    dcts   = np.concatenate([fd, rd])
    clips  = np.concatenate([fc, rc])
    labels = np.concatenate([fl, rl])

    scaler   = StandardScaler()
    dcts_sc  = scaler.fit_transform(dcts).astype(np.float32)
    return waves, dcts_sc, clips, labels, scaler


def build_test_arrays(method, fake, real, scaler):
    """Test set: method fakes + all reals, DCT scaled by given scaler."""
    fw = fake[method]["waves"]
    fc = fake[method]["clips"]
    fs = fake[method]["stems"]
    fl = np.ones(len(fw), np.float32)
    fd = scaler.transform(fake[method]["dcts"]).astype(np.float32) if len(fake[method]["dcts"]) else fake[method]["dcts"]

    rw = real["waves"]
    rc = real["clips"]
    rs = real["stems"]
    rl = np.zeros(len(rw), np.float32)
    rd = scaler.transform(real["dcts"]).astype(np.float32)

    waves  = np.concatenate([fw, rw])
    dcts   = np.concatenate([fd, rd])
    clips  = np.concatenate([fc, rc])
    labels = np.concatenate([fl, rl])
    stems  = fs + rs
    return waves, dcts, clips, labels, stems


# ── Training & evaluation ─────────────────────────────────────────────────────

def train_model(model, waves, dcts, clips, labels, seed, n_epochs=30, lr=1e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    n_fake = int(labels.sum()); n_real = int((labels == 0).sum())
    pos_w  = torch.tensor([n_real / max(n_fake, 1)], device=DEVICE)
    crit   = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(waves), torch.from_numpy(dcts),
                      torch.from_numpy(clips), torch.from_numpy(labels)),
        batch_size=64, shuffle=True,
        generator=torch.Generator().manual_seed(seed))
    model.train()
    for _ in range(n_epochs):
        for wb, db, cb, lb in loader:
            wb, db, cb, lb = wb.to(DEVICE), db.to(DEVICE), cb.to(DEVICE), lb.to(DEVICE)
            opt.zero_grad()
            crit(model(wb, db, cb), lb).backward()
            opt.step()
    return model


def eval_model(model, waves, dcts, clips, labels, stems):
    model.eval()
    probs = []
    W = torch.from_numpy(waves).to(DEVICE)
    D = torch.from_numpy(dcts).to(DEVICE)
    C = torch.from_numpy(clips).to(DEVICE)
    with torch.no_grad():
        for i in range(0, len(W), 256):
            probs.append(torch.sigmoid(model(W[i:i+256], D[i:i+256], C[i:i+256])).cpu().numpy())
    probs = np.concatenate(probs)
    df = pd.DataFrame({"stem": stems, "prob": probs, "label": labels})
    dv = df.groupby("stem").agg({"prob": "mean", "label": "first"}).reset_index()
    if dv["label"].nunique() < 2:
        return float("nan")
    return float(roc_auc_score(dv["label"], dv["prob"]))


# ── Experiment 1: LOMO ────────────────────────────────────────────────────────

def run_lomo(fake, real, out_path):
    results = {}
    if out_path.exists():
        with open(out_path) as f:
            results = json.load(f)
        done = sum(1 for m in ALL_METHODS if m in results and "mean" in results[m])
        print(f"  Resuming LOMO — {done}/22 folds done")

    t0 = time.time()
    for fold_i, (tag, held_out) in enumerate(METHOD_ORDER):
        if held_out in results and "mean" in results[held_out]:
            stored = results[held_out]
            print(f"  [{fold_i+1:02d}/22] {held_out:<20} SKIP  mean={stored['mean']:.4f}")
            continue

        train_methods = [m for m in ALL_METHODS if m != held_out]
        tr_w, tr_d, tr_c, tr_l, scaler = build_train_arrays(train_methods, fake, real)
        te_w, te_d, te_c, te_l, te_s   = build_test_arrays(held_out, fake, real, scaler)

        nft, nrt = int(tr_l.sum()), int((tr_l == 0).sum())
        nfe, nre = int(te_l.sum()), int((te_l == 0).sum())
        print(f"  [{fold_i+1:02d}/22] {tag}: {held_out:<20} tr={nft}F+{nrt}R  te={nfe}F+{nre}R")

        seed_aucs = []
        for seed in SEEDS_LOMO:
            model = FusionB().to(DEVICE)
            model = train_model(model, tr_w, tr_d, tr_c, tr_l, seed)
            auc   = eval_model(model, te_w, te_d, te_c, te_l, te_s)
            seed_aucs.append(auc)

        valid = [a for a in seed_aucs if not np.isnan(a)]
        results[held_out] = {
            "mean":      float(np.mean(valid)) if valid else float("nan"),
            "std":       float(np.std(valid))  if valid else float("nan"),
            "seed_aucs": [float(a) for a in seed_aucs],
        }
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

        elapsed = time.time() - t0
        print(f"             AUC={results[held_out]['mean']:.4f}±{results[held_out]['std']:.4f}  "
              f"seeds={[f'{a:.3f}' for a in seed_aucs]}  {elapsed/60:.1f}min")

    return results


# ── Experiment 2: Full Training ───────────────────────────────────────────────

def run_full_training(fake, real, out_path):
    results = {}
    if out_path.exists():
        with open(out_path) as f:
            results = json.load(f)
        done = len(results.get("_seeds_done", []))
        print(f"  Resuming Full Training — {done}/{len(SEEDS_FULL)} seeds done")

    for k in ("_seeds_done", "_seed_method_aucs"):
        if k not in results:
            results[k] = {} if k == "_seed_method_aucs" else []

    seeds_done       = results["_seeds_done"]
    seed_method_aucs = results["_seed_method_aucs"]
    remaining        = [s for s in SEEDS_FULL if s not in seeds_done]

    if remaining:
        tr_w, tr_d, tr_c, tr_l, scaler = build_train_arrays(ALL_METHODS, fake, real)
        print(f"  Train: {int(tr_l.sum())}F + {int((tr_l==0).sum())}R = {len(tr_l)} total (all 22 methods)")

        test_sets = {}
        for _, method in METHOD_ORDER:
            test_sets[method] = build_test_arrays(method, fake, real, scaler)

        t0 = time.time()
        for seed in remaining:
            model = FusionB().to(DEVICE)
            model = train_model(model, tr_w, tr_d, tr_c, tr_l, seed)

            seed_aucs = {}
            for _, method in METHOD_ORDER:
                te_w, te_d, te_c, te_l, te_s = test_sets[method]
                seed_aucs[method] = eval_model(model, te_w, te_d, te_c, te_l, te_s)

            seed_method_aucs[str(seed)] = seed_aucs
            seeds_done.append(seed)
            results["_seeds_done"]       = seeds_done
            results["_seed_method_aucs"] = seed_method_aucs

            valid   = [v for v in seed_aucs.values() if not np.isnan(v)]
            elapsed = time.time() - t0
            print(f"  seed={seed:>4}  avg={np.mean(valid):.4f}  {elapsed/60:.1f}min")

            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

    # Aggregate across seeds
    all_seed_data = list(seed_method_aucs.values())
    for _, method in METHOD_ORDER:
        aucs = [sd[method] for sd in all_seed_data
                if method in sd and not np.isnan(sd[method])]
        results[method] = {
            "mean":      float(np.mean(aucs)) if aucs else float("nan"),
            "std":       float(np.std(aucs))  if aucs else float("nan"),
            "seed_aucs": [float(a) for a in aucs],
        }

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    return results


# ── Experiment 3: Direct GF-eval ──────────────────────────────────────────────

def run_direct_gfeval(fake, real, out_path):
    results = {}
    if out_path.exists():
        with open(out_path) as f:
            results = json.load(f)
        done = len(results.get("_seeds_done", []))
        print(f"  Resuming Direct GF-eval — {done}/{len(SEEDS_GF)} seeds done")

    for k in ("_seeds_done", "_seed_method_aucs"):
        if k not in results:
            results[k] = {} if k == "_seed_method_aucs" else []

    seeds_done       = results["_seeds_done"]
    seed_method_aucs = results["_seed_method_aucs"]
    remaining        = [s for s in SEEDS_GF if s not in seeds_done]

    if remaining:
        tr_w, tr_d, tr_c, tr_l, scaler = build_train_arrays(["Celeb-DF-v2"], fake, real)
        print(f"  Train: {int(tr_l.sum())}F + {int((tr_l==0).sum())}R (Celeb-DF-v2 fakes + all reals)")

        test_sets = {}
        for method in GF_METHODS:
            test_sets[method] = build_test_arrays(method, fake, real, scaler)

        t0 = time.time()
        for seed in remaining:
            model = FusionB().to(DEVICE)
            model = train_model(model, tr_w, tr_d, tr_c, tr_l, seed)

            seed_aucs = {}
            for method in GF_METHODS:
                te_w, te_d, te_c, te_l, te_s = test_sets[method]
                seed_aucs[method] = eval_model(model, te_w, te_d, te_c, te_l, te_s)

            seed_method_aucs[str(seed)] = seed_aucs
            seeds_done.append(seed)
            results["_seeds_done"]       = seeds_done
            results["_seed_method_aucs"] = seed_method_aucs

            valid   = [v for v in seed_aucs.values() if not np.isnan(v)]
            elapsed = time.time() - t0
            print(f"  seed={seed:>4}  avg={np.mean(valid):.4f}  {elapsed/60:.1f}min")

            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

    # Aggregate
    all_seed_data = list(seed_method_aucs.values())
    for method in GF_METHODS:
        aucs = [sd[method] for sd in all_seed_data
                if method in sd and not np.isnan(sd[method])]
        results[method] = {
            "mean":      float(np.mean(aucs)) if aucs else float("nan"),
            "std":       float(np.std(aucs))  if aucs else float("nan"),
            "seed_aucs": [float(a) for a in aucs],
        }

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    return results


# ── Results table ─────────────────────────────────────────────────────────────

def print_combined_table(lomo, full, gfeval):
    print(f"\n{'='*102}")
    print(f"  CLIP Fusion-B — Three Protocols vs rPPG+DCT Baseline")
    print(f"{'='*102}")
    hdr = (f"  {'Method':<22} | {'rPPG+DCT LOMO':>13} | "
           f"{'CLIP-B LOMO':>13} | {'CLIP-B Full':>13} | {'CLIP-B GF-eval':>14}")
    print(hdr)
    print("  " + "─" * 82)

    cat_data = {
        tag: {"rd": [], "lm": [], "ft": [], "gf": []}
        for tag in ("FS", "FR", "TF")
    }

    for tag, method in METHOD_ORDER:
        rd  = RPPG_DCT_LOMO.get(method, float("nan"))
        lm  = lomo.get(method, {})
        ft  = full.get(method, {})
        gf  = gfeval.get(method, {})

        lm_s = f"{lm.get('mean', float('nan')):.3f}±{lm.get('std', 0):.3f}"
        ft_s = f"{ft.get('mean', float('nan')):.3f}±{ft.get('std', 0):.3f}"
        gf_s = (f"{gf.get('mean', float('nan')):.3f}±{gf.get('std', 0):.3f}"
                if method != "Celeb-DF-v2" else "—")

        print(f"  {tag}: {method:<18} | {rd:>13.3f} | {lm_s:>13} | {ft_s:>13} | {gf_s:>14}")

        cd = cat_data[tag]
        if not np.isnan(rd):
            cd["rd"].append(rd)
        lm_mean = lm.get("mean", float("nan"))
        if not np.isnan(lm_mean):
            cd["lm"].append(lm_mean)
        ft_mean = ft.get("mean", float("nan"))
        if not np.isnan(ft_mean):
            cd["ft"].append(ft_mean)
        gf_mean = gf.get("mean", float("nan"))
        if method != "Celeb-DF-v2" and not np.isnan(gf_mean):
            cd["gf"].append(gf_mean)

    print("  " + "─" * 82)
    for tag, name in [("FS", "FS avg"), ("FR", "FR avg"), ("TF", "TF avg")]:
        cd = cat_data[tag]
        rd = np.mean(cd["rd"]) if cd["rd"] else float("nan")
        lm = np.mean(cd["lm"]) if cd["lm"] else float("nan")
        ft = np.mean(cd["ft"]) if cd["ft"] else float("nan")
        gf = np.mean(cd["gf"]) if cd["gf"] else float("nan")
        print(f"  {name:<22} | {rd:>13.3f} | {lm:>13.3f} | {ft:>13.3f} | {gf:>14.3f}")

    # Overall
    all_rd = [RPPG_DCT_LOMO[m] for _, m in METHOD_ORDER]
    all_lm = [lomo.get(m, {}).get("mean", float("nan")) for _, m in METHOD_ORDER]
    all_ft = [full.get(m, {}).get("mean", float("nan")) for _, m in METHOD_ORDER]
    all_gf = [gfeval.get(m, {}).get("mean", float("nan")) for _, m in METHOD_ORDER
              if m != "Celeb-DF-v2"]

    lm_mean = np.nanmean(all_lm)
    lm_std  = np.nanstd([v for v in all_lm if not np.isnan(v)])
    ft_mean = np.nanmean(all_ft)
    ft_std  = np.nanstd([v for v in all_ft if not np.isnan(v)])
    gf_mean = np.nanmean(all_gf)
    gf_std  = np.nanstd([v for v in all_gf if not np.isnan(v)])

    print("  " + "─" * 82)
    print(f"  {'OVERALL':<22} | {np.mean(all_rd):>13.3f} | "
          f"{lm_mean:.3f}±{lm_std:.3f}  | "
          f"{ft_mean:.3f}±{ft_std:.3f}  | "
          f"{gf_mean:.3f}±{gf_std:.3f}")

    # Protocol comparison table
    print(f"\n{'='*80}")
    print(f"  PROTOCOL COMPARISON — CLIP Fusion-B vs Effort")
    print(f"{'='*80}")
    print(f"  {'Protocol':<40} | {'rPPG+DCT':>8} | {'CLIP+rPPG+DCT':>13} | {'vs Effort':>9}")
    print(f"  {'─'*78}")
    rows = [
        ("GF-eval direct (CelebDF-v2 only)",   0.734, gf_mean),
        ("FF++ pretrain → CelebDF-v2 GF-eval", 0.535, 0.866),
        ("LOMO (22 methods)",                   0.918, lm_mean),
        ("Full training (all 22 methods)",      0.951, ft_mean),
        ("Effort (SOTA, ICML 2025)",            0.830, EFFORT),
    ]
    for label, rppg_v, clip_v in rows:
        if label.startswith("Effort"):
            print(f"  {label:<40} | {rppg_v:>8.3f} | {'0.830':>13} | {'baseline':>9}")
        elif np.isnan(clip_v):
            print(f"  {label:<40} | {rppg_v:>8.3f} | {'pending':>13} |")
        else:
            print(f"  {label:<40} | {rppg_v:>8.3f} | {clip_v:>13.3f} | {clip_v - EFFORT:>+9.3f}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    today   = datetime.now().strftime("%-m_%d_%Y")
    out_dir = DATA_ROOT / "results" / today
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("  CLIP Fusion-B — LOMO + Full Training + Direct GF-eval")
    print("=" * 72)
    print(f"  Device:    {DEVICE}")
    print(f"  Methods:   22 (all Celeb-DF++)")
    print(f"  Out dir:   {out_dir}")
    print(f"  LOMO:      22 folds × {len(SEEDS_LOMO)} seeds")
    print(f"  Full:      {len(SEEDS_FULL)} seeds, all 22 methods")
    print(f"  GF-eval:   {len(SEEDS_GF)} seeds, Celeb-DF-v2 → 21 methods")

    # Load DCT
    print("\n  Loading DCT features...")
    lip_df     = pd.read_csv(DATA_ROOT / "dct_celebdf_lip.csv")
    dct_lookup = {row["video_id"]: row[DCT_COLS].values.astype(np.float32)
                  for _, row in lip_df.iterrows()}
    print(f"  DCT entries: {len(dct_lookup)}")

    # Load CLIP features (build unified lookup)
    print("  Loading CLIP features...")
    t0 = time.time()
    clip_lookup = {}
    for method, cat in METHOD_CATEGORY.items():
        feat_dir = CLIP_DIR / cat / method
        if feat_dir.exists():
            for p in sorted(feat_dir.glob("*.npy")):
                clip_lookup[f"{method}__{p.stem}"] = np.load(p).astype(np.float32)
    for source in ("Celeb-real", "YouTube-real"):
        feat_dir = CLIP_DIR / source
        if feat_dir.exists():
            for p in sorted(feat_dir.glob("*.npy")):
                clip_lookup[p.stem] = np.load(p).astype(np.float32)
    print(f"  CLIP entries: {len(clip_lookup)}  ({(time.time()-t0)/60:.1f} min)")

    # Preload waveforms + all modalities
    print()
    t0 = time.time()
    fake, real = preload_all(dct_lookup, clip_lookup)
    print(f"  Preload done in {(time.time()-t0)/60:.1f} min")

    # ── Exp 1: LOMO ───────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print(f"  EXPERIMENT 1 — LOMO (leave-one-method-out, 22 × {len(SEEDS_LOMO)} seeds)")
    print(f"{'='*72}")
    t1 = time.time()
    lomo_path    = out_dir / "clip_lomo.json"
    lomo_results = run_lomo(fake, real, lomo_path)
    print(f"\n  LOMO done in {(time.time()-t1)/60:.0f} min  →  {lomo_path}")

    # ── Exp 2: Full Training ──────────────────────────────────────────────
    print(f"\n{'='*72}")
    print(f"  EXPERIMENT 2 — Full Training (all 22 methods, {len(SEEDS_FULL)} seeds)")
    print(f"{'='*72}")
    t2 = time.time()
    full_path    = out_dir / "clip_full_training.json"
    full_results = run_full_training(fake, real, full_path)
    print(f"\n  Full training done in {(time.time()-t2)/60:.0f} min  →  {full_path}")

    # ── Exp 3: Direct GF-eval ─────────────────────────────────────────────
    print(f"\n{'='*72}")
    print(f"  EXPERIMENT 3 — Direct GF-eval (Celeb-DF-v2 → 21 methods, {len(SEEDS_GF)} seeds)")
    print(f"{'='*72}")
    t3 = time.time()
    gf_path    = out_dir / "clip_direct_gfeval.json"
    gf_results = run_direct_gfeval(fake, real, gf_path)
    print(f"\n  Direct GF-eval done in {(time.time()-t3)/60:.0f} min  →  {gf_path}")

    # ── Combined table ─────────────────────────────────────────────────────
    print_combined_table(lomo_results, full_results, gf_results)

    t_total = time.time() - t1 + (time.time() - t2) + (time.time() - t3)
    print(f"\n  Saved:")
    print(f"    {lomo_path}")
    print(f"    {full_path}")
    print(f"    {gf_path}")


if __name__ == "__main__":
    main()

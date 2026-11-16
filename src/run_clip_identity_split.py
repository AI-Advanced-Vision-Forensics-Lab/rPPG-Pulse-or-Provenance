#!/usr/bin/env python3
"""
run_clip_identity_split.py — CLIP Fusion-B with subject-independent identity split.

Eliminates CLIP identity leakage by ensuring 9 test celebrities are never
seen during training in any method or category. Same split as Paper 1.

Split (by source identity in filename stem):
  TEST (9):  id0 id4 id6 id11 id13 id16 id23 id27 id54
  VAL  (9):  id8 id12 id19 id22 id34 id42 id44 id52 id56
  TRAIN(41): all remaining celebrities

Source identity extraction:
  FaceSwap/FaceReenact  id0_id16_0001     → id0  (first token)
  TalkingFace           id4_0001_test_... → id4  (first token)
  Celeb-real            id0_0000          → id0  (first token)
  YouTube-real          00000             → None → always train

Training: all 22 methods, train identities, 30 epochs + early stopping on val AUC.
Evaluation: per method, test identities only (fakes vs Celeb-real test).
5 seeds [42, 7, 123, 999, 2024], mean ± std.

Saves: data/results/{M_DD_YYYY}/clip_identity_split.json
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
SEEDS      = [42, 7, 123, 999, 2024]

# Locked identity split (same as Paper 1)
TEST_IDS  = {'id0', 'id4', 'id6', 'id11', 'id13', 'id16', 'id23', 'id27', 'id54'}
VAL_IDS   = {'id8', 'id12', 'id19', 'id22', 'id34', 'id42', 'id44', 'id52', 'id56'}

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
    ("FR", "LIA"),           ("FR", "LivePortrait"), ("FR", "MCNET"), ("FR", "TPSMM"),
    ("TF", "AniTalker"),     ("TF", "EchoMimic"),   ("TF", "EDTalk"),
    ("TF", "FLOAT"),         ("TF", "IP_LAP"),      ("TF", "Real3DPortrait"),
    ("TF", "SadTalker"),
]
ALL_METHODS = [m for _, m in METHOD_ORDER]

# Reference values for the output table
RPPG_DCT_LOMO = {
    "BlendFace": 0.950, "Celeb-DF-v2": 0.893, "GHOST": 0.923,
    "HifiFace":  0.941, "InSwapper":   0.939, "MobileFaceSwap": 0.952,
    "SimSwap":   0.935, "UniFace":     0.929,
    "DaGAN":     0.915, "FSRT":        0.947, "HyperReenact": 0.948,
    "LIA":       0.894, "LivePortrait": 0.843, "MCNET": 0.938, "TPSMM": 0.938,
    "AniTalker": 0.925, "EchoMimic":   0.861, "EDTalk": 0.896,
    "FLOAT":     0.945, "IP_LAP":      0.851, "Real3DPortrait": 0.930, "SadTalker": 0.896,
}
CLIP_FF_GFEVAL = {  # Phase 10: FF++pretrain → Celeb-DF-v2 → GF-eval per method
    "BlendFace": 0.987, "Celeb-DF-v2": None, "GHOST": 0.972,
    "HifiFace":  0.971, "InSwapper":   0.972, "MobileFaceSwap": 0.971,
    "SimSwap":   0.954, "UniFace":     0.987,
    "DaGAN":     0.747, "FSRT":        0.875, "HyperReenact": 0.975,
    "LIA":       0.799, "LivePortrait": 0.730, "MCNET": 0.811, "TPSMM": 0.805,
    "AniTalker": 0.742, "EchoMimic":   0.762, "EDTalk": 0.910,
    "FLOAT":     0.862, "IP_LAP":      0.738, "Real3DPortrait": 0.967, "SadTalker": 0.647,
}


# ── Identity split logic ───────────────────────────────────────────────────────

def source_id(raw_stem):
    """
    Extract the source celebrity ID from a raw video stem.
    All fake and Celeb-real stems start with the source ID.
      id0_id16_0001     → id0
      id4_0001_test_... → id4
      id0_0000          → id0  (Celeb-real base_id)
    Returns None for YouTube-real (stems like '00000').
    """
    first = raw_stem.split('_')[0]
    return first if first.startswith('id') else None


def split_of(raw_stem):
    """Return 'train', 'val', or 'test' for a raw video stem."""
    sid = source_id(raw_stem)
    if sid is None:
        return 'train'  # YouTube-real
    if sid in TEST_IDS:
        return 'test'
    if sid in VAL_IDS:
        return 'val'
    return 'train'


# ── Model ─────────────────────────────────────────────────────────────────────

class FusionB(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.clip_enc      = nn.Sequential(nn.Linear(CLIP_DIM, 256), nn.ReLU(), nn.Dropout(dropout))
        self.rppg_enc      = nn.Sequential(nn.Linear(160, 256),      nn.ReLU(), nn.Dropout(dropout))
        self.dct_enc       = nn.Sequential(nn.Linear(64, 256),       nn.ReLU(), nn.Dropout(dropout))
        self.weight_logits = nn.Linear(3, 3)
        self.classifier    = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, w, d, c):
        h_c = F.normalize(self.clip_enc(c),  dim=-1)
        h_w = F.normalize(self.rppg_enc(w),  dim=-1)
        h_d = F.normalize(self.dct_enc(d),   dim=-1)
        dummy = torch.ones(c.size(0), 3, device=c.device)
        wts   = F.softmax(self.weight_logits(dummy), dim=-1)
        h     = wts[:, 0:1] * h_c + wts[:, 1:2] * h_w + wts[:, 2:3] * h_d
        return self.classifier(h).squeeze(-1)


# ── Data loading ──────────────────────────────────────────────────────────────

def zscore(w):
    return (w - w.mean()) / (w.std() + 1e-6)


def preload_all(dct_lookup, clip_lookup):
    """
    Load all waveforms + DCT + CLIP features.
    Partition each video into train/val/test by source identity.
    Returns (fake, real) dicts, each keyed by split.
    """
    print("  Loading fake waveforms...")
    fake = {}
    for method, cat in METHOD_CATEGORY.items():
        method_dir = CELEB_WAVE / cat / method
        splits = {"train": [], "val": [], "test": []}

        for p in sorted(method_dir.glob("*.npy")):
            raw_stem = p.stem
            vid_id   = f"{method}__{raw_stem}"
            d = dct_lookup.get(vid_id)
            c = clip_lookup.get(vid_id)
            if d is None or c is None:
                continue
            sp = split_of(raw_stem)
            splits[sp].append({
                "wave": zscore(np.load(p).astype(np.float32)),
                "dct":  d,
                "clip": c,
                "stem": vid_id,
            })

        fake[method] = {}
        for sp in ("train", "val", "test"):
            items = splits[sp]
            if items:
                fake[method][sp] = {
                    "waves": np.stack([x["wave"] for x in items]).astype(np.float32),
                    "dcts":  np.stack([x["dct"]  for x in items]).astype(np.float32),
                    "clips": np.stack([x["clip"] for x in items]).astype(np.float32),
                    "stems": [x["stem"] for x in items],
                }
            else:
                fake[method][sp] = {
                    "waves": np.zeros((0, 160),     np.float32),
                    "dcts":  np.zeros((0, 64),      np.float32),
                    "clips": np.zeros((0, CLIP_DIM), np.float32),
                    "stems": [],
                }
        counts = {sp: len(splits[sp]) for sp in ("train", "val", "test")}
        print(f"    {cat}/{method}: train={counts['train']} val={counts['val']} test={counts['test']}")

    print("  Loading real waveforms...")
    real_splits = {"train": [], "val": [], "test": []}
    for source in ("Celeb-real", "YouTube-real"):
        for p in sorted((CELEB_WAVE / source).glob("*.npy")):
            vid_id  = p.stem
            base_id = re.sub(r'_w\d+$', '', vid_id)
            d = dct_lookup.get(vid_id)
            c = clip_lookup.get(base_id)
            if d is None or c is None:
                continue
            sp = split_of(base_id)
            real_splits[sp].append({
                "wave": zscore(np.load(p).astype(np.float32)),
                "dct":  d,
                "clip": c,
                "stem": base_id,
            })

    real = {}
    for sp in ("train", "val", "test"):
        items = real_splits[sp]
        if items:
            real[sp] = {
                "waves": np.stack([x["wave"] for x in items]).astype(np.float32),
                "dcts":  np.stack([x["dct"]  for x in items]).astype(np.float32),
                "clips": np.stack([x["clip"] for x in items]).astype(np.float32),
                "stems": [x["stem"] for x in items],
            }
        else:
            real[sp] = {
                "waves": np.zeros((0, 160),     np.float32),
                "dcts":  np.zeros((0, 64),      np.float32),
                "clips": np.zeros((0, CLIP_DIM), np.float32),
                "stems": [],
            }
    for sp in ("train", "val", "test"):
        print(f"    Real {sp}: {len(real_splits[sp])} windows")

    return fake, real


def verify_no_leakage(fake, real):
    """Verify test/val identity keys never appear in train split."""
    print("\n  Verifying identity disjointness...")
    leakage = False

    for method in ALL_METHODS:
        for sp_check in ("val", "test"):
            for stem in fake[method][sp_check]["stems"]:
                raw = stem.split('__')[1]
                sid = source_id(raw)
                if sid and sid in (TEST_IDS if sp_check == "test" else VAL_IDS):
                    # Check it's not also in train
                    train_ids = {source_id(s.split('__')[1]) for s in fake[method]["train"]["stems"]}
                    if sid in train_ids:
                        print(f"  LEAKAGE: {method} {sp_check} id={sid} also in train!")
                        leakage = True

    test_real_ids = {source_id(s) for s in real["test"]["stems"]}
    train_real_ids = {source_id(s) for s in real["train"]["stems"]}
    overlap = test_real_ids & train_real_ids - {None}
    if overlap:
        print(f"  LEAKAGE: real test ids in real train: {overlap}")
        leakage = True

    if not leakage:
        print("  PASS — no identity leakage between splits")
    return not leakage


def print_split_stats(fake, real):
    """Print per-category split size table."""
    print(f"\n  {'Category':<12} | {'Train fakes':>11} | {'Val fakes':>9} | "
          f"{'Test fakes':>10} | {'Train real':>10} | {'Val real':>8} | {'Test real':>9}")
    print("  " + "─" * 79)

    cat_totals = {cat: {"train": 0, "val": 0, "test": 0}
                  for cat in ("FaceSwap", "FaceReenact", "TalkingFace")}

    for method, cat in METHOD_CATEGORY.items():
        for sp in ("train", "val", "test"):
            cat_totals[cat][sp] += len(fake[method][sp]["stems"])

    grand = {"train": 0, "val": 0, "test": 0}
    for cat, name in [("FaceSwap", "FaceSwap"), ("FaceReenact", "FaceReenact"), ("TalkingFace", "TalkingFace")]:
        t = cat_totals[cat]
        print(f"  {name:<12} | {t['train']:>11} | {t['val']:>9} | {t['test']:>10} | "
              f"{'':>10} | {'':>8} | {'':>9}")
        for sp in ("train", "val", "test"):
            grand[sp] += t[sp]

    tr = len(real["train"]["stems"]); vr = len(real["val"]["stems"]); ter = len(real["test"]["stems"])
    print(f"  {'Total':<12} | {grand['train']:>11} | {grand['val']:>9} | {grand['test']:>10} | "
          f"{tr:>10} | {vr:>8} | {ter:>9}")


# ── Build numpy arrays for a split ────────────────────────────────────────────

def build_arrays(methods, fake, real, split, scaler=None):
    """
    Concatenate fakes (given methods) + reals for the given split.
    If scaler is None, fit one on the data (train split).
    Returns (waves, dcts_scaled, clips, labels, stems, scaler).
    """
    fw = np.concatenate([fake[m][split]["waves"] for m in methods]) if methods else np.zeros((0,160), np.float32)
    fd = np.concatenate([fake[m][split]["dcts"]  for m in methods]) if methods else np.zeros((0,64),  np.float32)
    fc = np.concatenate([fake[m][split]["clips"] for m in methods]) if methods else np.zeros((0,CLIP_DIM), np.float32)
    fs = [s for m in methods for s in fake[m][split]["stems"]]
    fl = np.ones(len(fw), np.float32)

    rw = real[split]["waves"]; rd = real[split]["dcts"]
    rc = real[split]["clips"]; rs = real[split]["stems"]
    rl = np.zeros(len(rw), np.float32)

    waves  = np.concatenate([fw, rw])
    dcts   = np.concatenate([fd, rd])
    clips  = np.concatenate([fc, rc])
    labels = np.concatenate([fl, rl])
    stems  = fs + rs

    if scaler is None:
        scaler = StandardScaler()
        dcts_sc = scaler.fit_transform(dcts).astype(np.float32)
    else:
        dcts_sc = scaler.transform(dcts).astype(np.float32)

    return waves, dcts_sc, clips, labels, stems, scaler


# ── Training & evaluation ─────────────────────────────────────────────────────

def train_epoch(model, loader, crit, opt):
    model.train()
    for wb, db, cb, lb in loader:
        wb, db, cb, lb = wb.to(DEVICE), db.to(DEVICE), cb.to(DEVICE), lb.to(DEVICE)
        opt.zero_grad()
        crit(model(wb, db, cb), lb).backward()
        opt.step()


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


def train_with_early_stop(model, tr_w, tr_d, tr_c, tr_l,
                          va_w, va_d, va_c, va_l, va_s,
                          seed, n_epochs=30, lr=1e-3, patience=5):
    torch.manual_seed(seed); np.random.seed(seed)
    n_fake = int(tr_l.sum()); n_real = int((tr_l == 0).sum())
    pos_w  = torch.tensor([n_real / max(n_fake, 1)], device=DEVICE)
    crit   = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(tr_w), torch.from_numpy(tr_d),
                      torch.from_numpy(tr_c), torch.from_numpy(tr_l)),
        batch_size=64, shuffle=True,
        generator=torch.Generator().manual_seed(seed))

    best_auc = -1.0
    best_state = None
    no_improve = 0
    for ep in range(n_epochs):
        train_epoch(model, loader, crit, opt)
        val_auc = eval_model(model, va_w, va_d, va_c, va_l, va_s)
        if np.isnan(val_auc) or val_auc > best_auc:
            best_auc   = val_auc if not np.isnan(val_auc) else best_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_auc


# ── Per-method test evaluation ─────────────────────────────────────────────────

def eval_per_method(model, fake, real, scaler):
    """Evaluate AUC per method using only test-split data."""
    aucs = {}
    te_r_w  = real["test"]["waves"]
    te_r_d  = scaler.transform(real["test"]["dcts"]).astype(np.float32)
    te_r_c  = real["test"]["clips"]
    te_r_s  = real["test"]["stems"]
    te_r_l  = np.zeros(len(te_r_w), np.float32)

    for method in ALL_METHODS:
        fw = fake[method]["test"]["waves"]
        fd = scaler.transform(fake[method]["test"]["dcts"]).astype(np.float32) \
             if len(fake[method]["test"]["dcts"]) else fake[method]["test"]["dcts"]
        fc = fake[method]["test"]["clips"]
        fs = fake[method]["test"]["stems"]
        fl = np.ones(len(fw), np.float32)

        te_w = np.concatenate([fw, te_r_w])
        te_d = np.concatenate([fd, te_r_d])
        te_c = np.concatenate([fc, te_r_c])
        te_l = np.concatenate([fl, te_r_l])
        te_s = fs + te_r_s

        aucs[method] = eval_model(model, te_w, te_d, te_c, te_l, te_s)
    return aucs


# ── Main experiment ────────────────────────────────────────────────────────────

def run_identity_split(fake, real, out_path):
    results = {}
    if out_path.exists():
        with open(out_path) as f:
            results = json.load(f)
        done = len(results.get("_seeds_done", []))
        print(f"  Resuming — {done}/{len(SEEDS)} seeds done")

    for k in ("_seeds_done", "_seed_method_aucs", "_seed_val_aucs", "_seed_best_epochs"):
        if k not in results:
            results[k] = {} if k in ("_seed_method_aucs",) else []

    seeds_done        = results["_seeds_done"]
    seed_method_aucs  = results["_seed_method_aucs"]
    remaining         = [s for s in SEEDS if s not in seeds_done]

    if not remaining:
        print("  All seeds done.")
    else:
        # Build train arrays (fit scaler)
        tr_w, tr_d, tr_c, tr_l, tr_s, scaler = build_arrays(ALL_METHODS, fake, real, "train")
        va_w, va_d, va_c, va_l, va_s, _      = build_arrays(ALL_METHODS, fake, real, "val", scaler)
        print(f"  Train: {int(tr_l.sum())}F + {int((tr_l==0).sum())}R = {len(tr_l)}")
        print(f"  Val:   {int(va_l.sum())}F + {int((va_l==0).sum())}R = {len(va_l)}")
        te_r = f"{len(real['test']['stems'])}R"
        print(f"  Test:  per-method fakes + {te_r}")

        t0 = time.time()
        for seed in remaining:
            model = FusionB().to(DEVICE)
            model, best_val = train_with_early_stop(
                model, tr_w, tr_d, tr_c, tr_l,
                va_w, va_d, va_c, va_l, va_s, seed)

            method_aucs = eval_per_method(model, fake, real, scaler)
            seed_method_aucs[str(seed)] = method_aucs
            seeds_done.append(seed)
            results["_seeds_done"]       = seeds_done
            results["_seed_method_aucs"] = seed_method_aucs

            valid   = [v for v in method_aucs.values() if not np.isnan(v)]
            elapsed = time.time() - t0
            print(f"  seed={seed:>4}  val_AUC={best_val:.4f}  "
                  f"test_avg={np.mean(valid):.4f}  {elapsed/60:.1f}min")

            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

    # Aggregate across seeds
    all_seed_data = list(seed_method_aucs.values())
    for method in ALL_METHODS:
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


# ── Results table ──────────────────────────────────────────────────────────────

def print_results_table(results):
    print(f"\n{'='*90}")
    print(f"  CLIP Fusion-B — Identity Split vs Reference Methods")
    print(f"{'='*90}")
    hdr = (f"  {'Method':<22} | {'rPPG+DCT LOMO':>13} | {'CLIP-B FF→GF':>12} | "
           f"{'CLIP-B ID-split':>15}")
    print(hdr)
    print("  " + "─" * 68)

    cat_data = {tag: {"rd": [], "gf": [], "id": []} for tag in ("FS", "FR", "TF")}

    for tag, method in METHOD_ORDER:
        rd  = RPPG_DCT_LOMO.get(method, float("nan"))
        gf  = CLIP_FF_GFEVAL.get(method)
        r   = results.get(method, {})
        mean = r.get("mean", float("nan"))
        std_ = r.get("std",  0.0)

        gf_s  = f"{gf:.3f}" if gf is not None else "     —"
        id_s  = f"{mean:.3f}±{std_:.3f}" if not np.isnan(mean) else "  pending"
        print(f"  {tag}: {method:<18} | {rd:>13.3f} | {gf_s:>12} | {id_s:>15}")

        cd = cat_data[tag]
        if not np.isnan(rd):              cd["rd"].append(rd)
        if gf is not None:                cd["gf"].append(gf)
        if not np.isnan(mean):            cd["id"].append(mean)

    print("  " + "─" * 68)
    for tag, name in [("FS", "FS avg"), ("FR", "FR avg"), ("TF", "TF avg")]:
        cd  = cat_data[tag]
        rd  = np.mean(cd["rd"]) if cd["rd"] else float("nan")
        gf  = np.mean(cd["gf"]) if cd["gf"] else float("nan")
        iid = np.mean(cd["id"]) if cd["id"] else float("nan")
        print(f"  {name:<22} | {rd:>13.3f} | {gf:>12.3f} | {iid:>15.3f}")

    all_rd  = [RPPG_DCT_LOMO[m] for _, m in METHOD_ORDER]
    all_gf  = [CLIP_FF_GFEVAL[m] for _, m in METHOD_ORDER if CLIP_FF_GFEVAL[m] is not None]
    all_id  = [results.get(m, {}).get("mean", float("nan")) for _, m in METHOD_ORDER]
    id_valid = [v for v in all_id if not np.isnan(v)]
    id_mean  = float(np.mean(id_valid)) if id_valid else float("nan")
    id_std   = float(np.std(id_valid))  if id_valid else float("nan")

    print("  " + "─" * 68)
    print(f"  {'OVERALL':<22} | {np.mean(all_rd):>13.3f} | "
          f"{np.mean(all_gf):>12.3f} | {id_mean:.3f}±{id_std:.3f}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    today   = datetime.now().strftime("%-m_%d_%Y")
    out_dir = DATA_ROOT / "results" / today
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "clip_identity_split.json"

    print("=" * 70)
    print("  CLIP Fusion-B — Subject-Independent Identity Split")
    print("=" * 70)
    print(f"  Device:  {DEVICE}")
    print(f"  Seeds:   {SEEDS}")
    print(f"  Test IDs ({len(TEST_IDS)}):  {sorted(TEST_IDS)}")
    print(f"  Val  IDs ({len(VAL_IDS)}):  {sorted(VAL_IDS)}")
    print(f"  Out:     {out_path}")

    # Load DCT
    print("\n  Loading DCT features...")
    lip_df     = pd.read_csv(DATA_ROOT / "dct_celebdf_lip.csv")
    dct_lookup = {row["video_id"]: row[DCT_COLS].values.astype(np.float32)
                  for _, row in lip_df.iterrows()}
    print(f"  DCT entries: {len(dct_lookup)}")

    # Load CLIP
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

    # Preload + partition by identity
    print()
    t0 = time.time()
    fake, real = preload_all(dct_lookup, clip_lookup)
    print(f"  Preload done in {(time.time()-t0)/60:.1f} min")

    # Verify no leakage
    verify_no_leakage(fake, real)
    print_split_stats(fake, real)

    # ── Sanity check: seed=42 only ─────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  SANITY CHECK — seed=42 only")
    print(f"{'='*70}")
    tr_w, tr_d, tr_c, tr_l, tr_s, sc42 = build_arrays(ALL_METHODS, fake, real, "train")
    va_w, va_d, va_c, va_l, va_s, _    = build_arrays(ALL_METHODS, fake, real, "val",   sc42)

    model42 = FusionB().to(DEVICE)
    model42, bv = train_with_early_stop(
        model42, tr_w, tr_d, tr_c, tr_l, va_w, va_d, va_c, va_l, va_s, seed=42)
    print(f"  Best val AUC (seed=42): {bv:.4f}")

    m42_aucs = eval_per_method(model42, fake, real, sc42)
    print(f"\n  Per-method test AUC (seed=42):")
    leakage_detected = False
    for tag, method in METHOD_ORDER:
        auc = m42_aucs.get(method, float("nan"))
        flag = "  *** AUC > 0.99 CHECK ***" if auc > 0.99 else ""
        if auc > 0.99:
            leakage_detected = True
        n_te = len(fake[method]["test"]["stems"])
        print(f"    {tag}: {method:<20}  n_test={n_te:>4}  AUC={auc:.4f}{flag}")

    if leakage_detected:
        print("\n  WARNING — some methods show AUC > 0.99. Inspect identity split.")
    else:
        print("\n  PASS — all methods AUC <= 0.99. Proceeding with full 5-seed run.")

    # ── Full 5-seed run ────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  FULL RUN — {len(SEEDS)} seeds")
    print(f"{'='*70}")
    t1 = time.time()
    results = run_identity_split(fake, real, out_path)
    print(f"\n  Done in {(time.time()-t1)/60:.0f} min  →  {out_path}")

    print_results_table(results)


if __name__ == "__main__":
    main()

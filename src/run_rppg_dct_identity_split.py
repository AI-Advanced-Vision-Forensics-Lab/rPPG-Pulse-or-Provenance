#!/usr/bin/env python3
"""
run_rppg_dct_identity_split.py — rPPG+DCT Concat-lip with subject-independent identity split.

Apples-to-apples baseline for clip_identity_split.py.
Same locked identity split as Paper 1 and the CLIP experiment.
No CLIP features — only rPPG waveforms + DCT lip features.

Split (by source identity):
  TEST (9):  id0 id4 id6 id11 id13 id16 id23 id27 id54
  VAL  (9):  id8 id12 id19 id22 id34 id42 id44 id52 id56
  TRAIN(41): all remaining celebrities

Model: Concat-lip
  rPPG enc: Linear(160→64)→BN→ReLU→Dropout(0.3)
  DCT  enc: Linear(64→64)→BN→ReLU→Dropout(0.3)
  Concat: 128-dim → Linear(128→64)→ReLU→Dropout→Linear(64→1)

Saves: data/results/{M_DD_YYYY}/rppg_dct_identity_split.json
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
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# ── Constants ─────────────────────────────────────────────────────────────────

import rppg_paths as RP   # release: paths from configs/paths.json
DATA_ROOT  = RP.DATA
CELEB_WAVE = DATA_ROOT / "waveforms" / "CelebDF"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DCT_COLS   = [f"dct_{i}" for i in range(64)]
SEEDS      = [42, 7, 123, 999, 2024]

TEST_IDS = {'id0', 'id4', 'id6', 'id11', 'id13', 'id16', 'id23', 'id27', 'id54'}
VAL_IDS  = {'id8', 'id12', 'id19', 'id22', 'id34', 'id42', 'id44', 'id52', 'id56'}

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

RPPG_DCT_LOMO = {
    "BlendFace": 0.950, "Celeb-DF-v2": 0.893, "GHOST": 0.923,
    "HifiFace":  0.941, "InSwapper":   0.939, "MobileFaceSwap": 0.952,
    "SimSwap":   0.935, "UniFace":     0.929,
    "DaGAN":     0.915, "FSRT":        0.947, "HyperReenact": 0.948,
    "LIA":       0.894, "LivePortrait": 0.843, "MCNET": 0.938, "TPSMM": 0.938,
    "AniTalker": 0.925, "EchoMimic":   0.861, "EDTalk": 0.896,
    "FLOAT":     0.945, "IP_LAP":      0.851, "Real3DPortrait": 0.930, "SadTalker": 0.896,
}
CLIP_ID_SPLIT = {
    "BlendFace": (0.988, 0.003), "Celeb-DF-v2": (0.916, 0.014), "GHOST": (0.973, 0.006),
    "HifiFace":  (0.962, 0.008), "InSwapper":   (0.976, 0.006), "MobileFaceSwap": (0.930, 0.018),
    "SimSwap":   (0.973, 0.011), "UniFace":     (0.967, 0.007),
    "DaGAN":     (0.966, 0.011), "FSRT":        (0.989, 0.010), "HyperReenact": (0.991, 0.004),
    "LIA":       (0.968, 0.013), "LivePortrait": (0.846, 0.022), "MCNET": (0.966, 0.011),
    "TPSMM":     (0.971, 0.011),
    "AniTalker": (0.968, 0.014), "EchoMimic":   (0.920, 0.036), "EDTalk": (0.972, 0.014),
    "FLOAT":     (0.927, 0.029), "IP_LAP":      (0.906, 0.015), "Real3DPortrait": (0.997, 0.003),
    "SadTalker": (0.932, 0.020),
}


# ── Identity split logic ───────────────────────────────────────────────────────

def source_id(raw_stem):
    first = raw_stem.split('_')[0]
    return first if first.startswith('id') else None

def split_of(raw_stem):
    sid = source_id(raw_stem)
    if sid is None:    return 'train'
    if sid in TEST_IDS: return 'test'
    if sid in VAL_IDS:  return 'val'
    return 'train'


# ── Model ─────────────────────────────────────────────────────────────────────

class ConcatLip(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.rppg_enc = nn.Sequential(
            nn.Linear(160, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout))
        self.dct_enc  = nn.Sequential(
            nn.Linear(64, 64),  nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, w, d):
        h = torch.cat([self.rppg_enc(w), self.dct_enc(d)], dim=-1)
        return self.classifier(h).squeeze(-1)


# ── Data loading ──────────────────────────────────────────────────────────────

def zscore(w):
    return (w - w.mean()) / (w.std() + 1e-6)


def preload_all(dct_lookup):
    print("  Loading fake waveforms...")
    fake = {}
    for method, cat in METHOD_CATEGORY.items():
        method_dir = CELEB_WAVE / cat / method
        splits = {"train": [], "val": [], "test": []}
        for p in sorted(method_dir.glob("*.npy")):
            vid_id = f"{method}__{p.stem}"
            d = dct_lookup.get(vid_id)
            if d is None:
                continue
            sp = split_of(p.stem)
            splits[sp].append({
                "wave": zscore(np.load(p).astype(np.float32)),
                "dct":  d,
                "stem": vid_id,
            })
        fake[method] = {}
        for sp in ("train", "val", "test"):
            items = splits[sp]
            fake[method][sp] = {
                "waves": np.stack([x["wave"] for x in items]).astype(np.float32) if items else np.zeros((0, 160), np.float32),
                "dcts":  np.stack([x["dct"]  for x in items]).astype(np.float32) if items else np.zeros((0, 64),  np.float32),
                "stems": [x["stem"] for x in items],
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
            if d is None:
                continue
            sp = split_of(base_id)
            real_splits[sp].append({
                "wave": zscore(np.load(p).astype(np.float32)),
                "dct":  d,
                "stem": base_id,
            })
    real = {}
    for sp in ("train", "val", "test"):
        items = real_splits[sp]
        real[sp] = {
            "waves": np.stack([x["wave"] for x in items]).astype(np.float32) if items else np.zeros((0, 160), np.float32),
            "dcts":  np.stack([x["dct"]  for x in items]).astype(np.float32) if items else np.zeros((0, 64),  np.float32),
            "stems": [x["stem"] for x in items],
        }
        print(f"    Real {sp}: {len(items)} windows")
    return fake, real


def verify_no_leakage(fake, real):
    bad = False
    train_fake_ids = set()
    for method in ALL_METHODS:
        for stem in fake[method]["train"]["stems"]:
            raw = stem.split('__')[1]
            sid = source_id(raw)
            if sid:
                train_fake_ids.add(sid)

    for method in ALL_METHODS:
        for stem in fake[method]["test"]["stems"]:
            raw = stem.split('__')[1]
            sid = source_id(raw)
            if sid and sid in train_fake_ids and sid in TEST_IDS:
                print(f"  LEAKAGE: {method} test id={sid} in train!")
                bad = True

    train_real_ids = {source_id(s) for s in real["train"]["stems"]} - {None}
    test_real_ids  = {source_id(s) for s in real["test"]["stems"]}  - {None}
    overlap = train_real_ids & test_real_ids & TEST_IDS
    if overlap:
        print(f"  LEAKAGE: real test ids in real train: {overlap}")
        bad = True

    if not bad:
        print("  PASS — zero identity leakage")
    return not bad


def print_split_stats(fake, real):
    print(f"\n  {'Category':<12} | {'Train fakes':>11} | {'Val fakes':>9} | {'Test fakes':>10}")
    print("  " + "─" * 50)
    cat_totals = {cat: {"train": 0, "val": 0, "test": 0}
                  for cat in ("FaceSwap", "FaceReenact", "TalkingFace")}
    for method, cat in METHOD_CATEGORY.items():
        for sp in ("train", "val", "test"):
            cat_totals[cat][sp] += len(fake[method][sp]["stems"])
    grand = {"train": 0, "val": 0, "test": 0}
    for cat in ("FaceSwap", "FaceReenact", "TalkingFace"):
        t = cat_totals[cat]
        print(f"  {cat:<12} | {t['train']:>11} | {t['val']:>9} | {t['test']:>10}")
        for sp in ("train", "val", "test"):
            grand[sp] += t[sp]
    for sp in ("train", "val", "test"):
        grand[sp] += len(real[sp]["stems"])
    tr = len(real["train"]["stems"]); vr = len(real["val"]["stems"]); ter = len(real["test"]["stems"])
    print(f"  {'Real':<12} | {tr:>11} | {vr:>9} | {ter:>10}")
    print(f"  {'Total':<12} | {grand['train']:>11} | {grand['val']:>9} | {grand['test']:>10}")


# ── Build arrays ───────────────────────────────────────────────────────────────

def build_arrays(methods, fake, real, split, scaler=None):
    fw = np.concatenate([fake[m][split]["waves"] for m in methods]) if methods else np.zeros((0, 160), np.float32)
    fd = np.concatenate([fake[m][split]["dcts"]  for m in methods]) if methods else np.zeros((0, 64),  np.float32)
    fs = [s for m in methods for s in fake[m][split]["stems"]]
    fl = np.ones(len(fw), np.float32)

    rw = real[split]["waves"]; rd = real[split]["dcts"]
    rs = real[split]["stems"]; rl = np.zeros(len(rw), np.float32)

    waves  = np.concatenate([fw, rw])
    dcts   = np.concatenate([fd, rd])
    labels = np.concatenate([fl, rl])
    stems  = fs + rs

    if scaler is None:
        scaler = StandardScaler()
        dcts_sc = scaler.fit_transform(dcts).astype(np.float32)
    else:
        dcts_sc = scaler.transform(dcts).astype(np.float32)

    return waves, dcts_sc, labels, stems, scaler


# ── Training & evaluation ──────────────────────────────────────────────────────

def eval_model(model, waves, dcts, labels, stems):
    model.eval()
    probs = []
    W = torch.from_numpy(waves).to(DEVICE)
    D = torch.from_numpy(dcts).to(DEVICE)
    with torch.no_grad():
        for i in range(0, len(W), 256):
            probs.append(torch.sigmoid(model(W[i:i+256], D[i:i+256])).cpu().numpy())
    probs = np.concatenate(probs)
    df = pd.DataFrame({"stem": stems, "prob": probs, "label": labels})
    dv = df.groupby("stem").agg({"prob": "mean", "label": "first"}).reset_index()
    if dv["label"].nunique() < 2:
        return float("nan")
    return float(roc_auc_score(dv["label"], dv["prob"]))


def train_with_early_stop(model, tr_w, tr_d, tr_l,
                          va_w, va_d, va_l, va_s_stems, va_labels,
                          seed, n_epochs=30, lr=1e-3, patience=5):
    torch.manual_seed(seed); np.random.seed(seed)
    n_fake = int(tr_l.sum()); n_real = int((tr_l == 0).sum())
    pos_w  = torch.tensor([n_real / max(n_fake, 1)], device=DEVICE)
    crit   = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(tr_w), torch.from_numpy(tr_d), torch.from_numpy(tr_l)),
        batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))

    best_auc   = -1.0
    best_state = None
    no_improve = 0

    for ep in range(n_epochs):
        model.train()
        for wb, db, lb in loader:
            wb, db, lb = wb.to(DEVICE), db.to(DEVICE), lb.to(DEVICE)
            opt.zero_grad()
            crit(model(wb, db), lb).backward()
            opt.step()

        val_auc = eval_model(model, va_w, va_d, va_labels, va_s_stems)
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


def eval_per_method(model, fake, real, scaler):
    aucs = {}
    te_r_w = real["test"]["waves"]
    te_r_d = scaler.transform(real["test"]["dcts"]).astype(np.float32)
    te_r_s = real["test"]["stems"]
    te_r_l = np.zeros(len(te_r_w), np.float32)

    for method in ALL_METHODS:
        fw = fake[method]["test"]["waves"]
        fd = scaler.transform(fake[method]["test"]["dcts"]).astype(np.float32) \
             if len(fake[method]["test"]["dcts"]) else fake[method]["test"]["dcts"]
        fs = fake[method]["test"]["stems"]
        fl = np.ones(len(fw), np.float32)

        te_w = np.concatenate([fw, te_r_w])
        te_d = np.concatenate([fd, te_r_d])
        te_l = np.concatenate([fl, te_r_l])
        te_s = fs + te_r_s

        aucs[method] = eval_model(model, te_w, te_d, te_l, te_s)
    return aucs


# ── Main experiment ────────────────────────────────────────────────────────────

def run_identity_split(fake, real, out_path):
    results = {}
    if out_path.exists():
        with open(out_path) as f:
            results = json.load(f)
        done = len(results.get("_seeds_done", []))
        print(f"  Resuming — {done}/{len(SEEDS)} seeds done")

    if "_seeds_done"       not in results: results["_seeds_done"]       = []
    if "_seed_method_aucs" not in results: results["_seed_method_aucs"] = {}

    seeds_done       = results["_seeds_done"]
    seed_method_aucs = results["_seed_method_aucs"]
    remaining        = [s for s in SEEDS if s not in seeds_done]

    if not remaining:
        print("  All seeds done.")
    else:
        tr_w, tr_d, tr_l, tr_s, scaler = build_arrays(ALL_METHODS, fake, real, "train")
        va_w, va_d, va_l, va_s, _      = build_arrays(ALL_METHODS, fake, real, "val", scaler)
        print(f"  Train: {int(tr_l.sum())}F + {int((tr_l==0).sum())}R = {len(tr_l)}")
        print(f"  Val:   {int(va_l.sum())}F + {int((va_l==0).sum())}R = {len(va_l)}")
        print(f"  Test:  per-method fakes + {len(real['test']['stems'])}R")

        t0 = time.time()
        for seed in remaining:
            model = ConcatLip().to(DEVICE)
            model, best_val = train_with_early_stop(
                model, tr_w, tr_d, tr_l, va_w, va_d, va_l, va_s, va_l, seed)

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

    # Aggregate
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
    print(f"  rPPG+DCT vs CLIP-B — Identity-Split (valid, zero leakage)")
    print(f"{'='*90}")
    hdr = (f"  {'Method':<22} | {'rPPG+DCT LOMO':>13} | {'rPPG+DCT ID-split':>17} | "
           f"{'CLIP-B ID-split':>15} | {'Δ CLIP-rPPG':>11}")
    print(hdr)
    print("  " + "─" * 86)

    cat_data = {tag: {"lomo": [], "rd_id": [], "cl_id": []} for tag in ("FS", "FR", "TF")}

    for tag, method in METHOD_ORDER:
        lomo  = RPPG_DCT_LOMO.get(method, float("nan"))
        r     = results.get(method, {})
        rd_m  = r.get("mean", float("nan"))
        rd_s  = r.get("std",  0.0)
        cl_m, cl_s = CLIP_ID_SPLIT.get(method, (float("nan"), 0.0))

        rd_str = f"{rd_m:.3f}±{rd_s:.3f}" if not np.isnan(rd_m) else "  pending"
        cl_str = f"{cl_m:.3f}±{cl_s:.3f}" if not np.isnan(cl_m) else "     —"
        if not np.isnan(rd_m) and not np.isnan(cl_m):
            delta_str = f"{cl_m - rd_m:+.3f}"
        else:
            delta_str = "     —"

        print(f"  {tag}: {method:<18} | {lomo:>13.3f} | {rd_str:>17} | {cl_str:>15} | {delta_str:>11}")

        cd = cat_data[tag]
        if not np.isnan(lomo):  cd["lomo"].append(lomo)
        if not np.isnan(rd_m):  cd["rd_id"].append(rd_m)
        if not np.isnan(cl_m):  cd["cl_id"].append(cl_m)

    print("  " + "─" * 86)
    for tag, name in [("FS", "FS avg"), ("FR", "FR avg"), ("TF", "TF avg")]:
        cd    = cat_data[tag]
        lomo  = np.mean(cd["lomo"])  if cd["lomo"]  else float("nan")
        rd_id = np.mean(cd["rd_id"]) if cd["rd_id"] else float("nan")
        cl_id = np.mean(cd["cl_id"]) if cd["cl_id"] else float("nan")
        delta = (cl_id - rd_id) if not (np.isnan(cl_id) or np.isnan(rd_id)) else float("nan")
        print(f"  {name:<22} | {lomo:>13.3f} | {rd_id:>17.3f} | {cl_id:>15.3f} | {delta:>+11.3f}")

    all_lomo  = [RPPG_DCT_LOMO[m] for _, m in METHOD_ORDER]
    all_rd_id = [results.get(m, {}).get("mean", float("nan")) for _, m in METHOD_ORDER]
    all_cl_id = [CLIP_ID_SPLIT[m][0] for _, m in METHOD_ORDER]
    rd_valid  = [v for v in all_rd_id if not np.isnan(v)]
    rd_mean   = float(np.mean(rd_valid)) if rd_valid else float("nan")
    rd_std    = float(np.std(rd_valid))  if rd_valid else float("nan")
    cl_mean   = float(np.mean(all_cl_id))
    cl_std    = 0.035  # from prior run
    delta_ov  = (cl_mean - rd_mean) if not np.isnan(rd_mean) else float("nan")

    print("  " + "─" * 86)
    print(f"  {'OVERALL':<22} | {np.mean(all_lomo):>13.3f} | "
          f"{rd_mean:.3f}±{rd_std:.3f}  | "
          f"{cl_mean:.3f}±{cl_std:.3f}  | {delta_ov:>+11.3f}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    today   = datetime.now().strftime("%-m_%d_%Y")
    out_dir = DATA_ROOT / "results" / today
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rppg_dct_identity_split.json"

    print("=" * 70)
    print("  rPPG+DCT Concat-lip — Subject-Independent Identity Split")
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

    # Preload waveforms + DCT, partitioned by identity
    print()
    t0 = time.time()
    fake, real = preload_all(dct_lookup)
    print(f"  Preload done in {(time.time()-t0)/60:.1f} min")

    # Verify
    print("\n  Verifying identity disjointness...")
    verify_no_leakage(fake, real)
    print_split_stats(fake, real)

    # ── Sanity check (seed=42 only) ────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  SANITY CHECK — seed=42 only")
    print(f"{'='*70}")
    tr_w, tr_d, tr_l, tr_s, sc42 = build_arrays(ALL_METHODS, fake, real, "train")
    va_w, va_d, va_l, va_s, _    = build_arrays(ALL_METHODS, fake, real, "val", sc42)

    model42 = ConcatLip().to(DEVICE)
    model42, bv = train_with_early_stop(
        model42, tr_w, tr_d, tr_l, va_w, va_d, va_l, va_s, va_l, seed=42)
    print(f"  Best val AUC (seed=42): {bv:.4f}")

    m42_aucs = eval_per_method(model42, fake, real, sc42)
    print(f"\n  Per-method test AUC (seed=42):")
    any_flag = False
    for tag, method in METHOD_ORDER:
        auc  = m42_aucs.get(method, float("nan"))
        n_te = len(fake[method]["test"]["stems"])
        flag = "  *** > 0.99 ***" if auc > 0.99 else ""
        if auc > 0.99:
            any_flag = True
        print(f"    {tag}: {method:<20}  n_test={n_te:>4}  AUC={auc:.4f}{flag}")

    valid_42 = [v for v in m42_aucs.values() if not np.isnan(v)]
    print(f"\n  Overall test AUC (seed=42): {np.mean(valid_42):.4f}")
    if any_flag:
        print("  NOTE: some methods > 0.99 — inspect if needed")
    else:
        print("  PASS — all methods <= 0.99. Proceeding with full run.")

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

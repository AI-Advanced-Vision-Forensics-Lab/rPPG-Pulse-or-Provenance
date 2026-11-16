#!/usr/bin/env python3
"""
run_lomo_benchmark.py — Leave-One-Method-Out (LOMO) benchmark on Celeb-DF-v3.

For each of the 22 fake methods:
  - Train on all other 21 methods' fakes + all real videos
  - Test on held-out method's fakes vs all real videos
  - Video-level AUC (mean prob per source video)

Models: rPPG-only 1D ResNet, DCT-lip MLP, Concat-lip FusionMLP
5 seeds [42, 7, 123, 999, 2024], mean ± std.

All waveforms and DCT preloaded into memory at startup (34 MB + 14 MB)
to avoid disk I/O overhead across 22 × 3 × 5 = 330 training runs.

Resumable per (model, held-out method).
"""

import json
import re
import sys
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
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS      = [42, 7, 123, 999, 2024]
EFFORT     = 0.844
DCT_COLS   = [f"dct_{i}" for i in range(64)]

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

ALL_METHODS = list(METHOD_CATEGORY.keys())

METHOD_ORDER = [
    ("FaceSwap",    "BlendFace"),
    ("FaceSwap",    "GHOST"),
    ("FaceSwap",    "HifiFace"),
    ("FaceSwap",    "InSwapper"),
    ("FaceSwap",    "MobileFaceSwap"),
    ("FaceSwap",    "SimSwap"),
    ("FaceSwap",    "UniFace"),
    ("FaceSwap",    "Celeb-DF-v2"),
    ("FaceReenact", "DaGAN"),
    ("FaceReenact", "FSRT"),
    ("FaceReenact", "HyperReenact"),
    ("FaceReenact", "LIA"),
    ("FaceReenact", "LivePortrait"),
    ("FaceReenact", "MCNET"),
    ("FaceReenact", "TPSMM"),
    ("TalkingFace", "AniTalker"),
    ("TalkingFace", "EchoMimic"),
    ("TalkingFace", "EDTalk"),
    ("TalkingFace", "FLOAT"),
    ("TalkingFace", "IP_LAP"),
    ("TalkingFace", "Real3DPortrait"),
    ("TalkingFace", "SadTalker"),
]


# ── Models ────────────────────────────────────────────────────────────────────

class BasicBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dropout=0.0):
        super().__init__()
        self.conv1    = nn.Conv1d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1      = nn.BatchNorm1d(out_ch)
        self.conv2    = nn.Conv1d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2      = nn.BatchNorm1d(out_ch)
        self.drop     = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.shortcut = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                          nn.BatchNorm1d(out_ch))
            if stride != 1 or in_ch != out_ch else nn.Identity()
        )

    def forward(self, x):
        return F.relu(self.bn2(self.conv2(self.drop(F.relu(self.bn1(self.conv1(x)))))) + self.shortcut(x))


class Waveform1DResNet(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        c1, c2, c3 = 32, 64, 128
        self.stem   = nn.Sequential(
            nn.Conv1d(1, c1, 7, padding=3, bias=False),
            nn.BatchNorm1d(c1), nn.ReLU(inplace=True), nn.MaxPool1d(2))
        self.stage1 = nn.Sequential(BasicBlock1D(c1, c1, dropout=dropout),
                                    BasicBlock1D(c1, c1, dropout=dropout))
        self.stage2 = nn.Sequential(BasicBlock1D(c1, c2, stride=2, dropout=dropout),
                                    BasicBlock1D(c2, c2, dropout=dropout))
        self.stage3 = nn.Sequential(BasicBlock1D(c2, c3, stride=2, dropout=dropout),
                                    BasicBlock1D(c3, c3, dropout=dropout))
        self.gap    = nn.AdaptiveAvgPool1d(1)
        self.fc     = nn.Linear(c3, 1)

    def forward(self, x, _d=None):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.fc(self.gap(self.stage3(self.stage2(self.stage1(self.stem(x))))).squeeze(-1)).squeeze(-1)


class DctMLP(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(64, 1),
        )

    def forward(self, _w, d):
        return self.net(d).squeeze(-1)


class FusionMLP(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.rppg_enc = nn.Sequential(
            nn.Linear(160, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout))
        self.dct_enc  = nn.Sequential(
            nn.Linear(64, 64),  nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout))
        self.fusion   = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, w, d):
        return self.fusion(torch.cat([self.rppg_enc(w), self.dct_enc(d)], 1)).squeeze(-1)


MODEL_SPECS = [
    ("rPPG-only",   "wave", Waveform1DResNet),
    ("DCT-lip",     "lip",  DctMLP),
    ("Concat-lip",  "lip",  FusionMLP),
]


# ── Data preloading ───────────────────────────────────────────────────────────

def zscore(w):
    return (w - w.mean()) / (w.std() + 1e-6)


def preload_all(dct_lip_lookup):
    """
    Load every waveform and matched (wave, dct) pair into memory, keyed by method.
    Returns:
      fake: dict method -> {"waves": (N,160), "matched_w": (M,160), "matched_d": (M,64),
                            "stems": [str]*N, "matched_stems": [str]*M}
      real: {"waves": (N,160), "matched_w": (M,160), "matched_d": (M,64),
             "stems": [str]*N, "matched_stems": [str]*M}
    stems for reals strip _w{k} suffix for video-level grouping.
    """
    print("  Preloading fake waveforms...")
    fake = {}
    for method, cat in METHOD_CATEGORY.items():
        method_dir = CELEB_WAVE / cat / method
        waves, stems = [], []
        mwaves, mdcts, mstems = [], [], []
        for p in sorted(method_dir.glob("*.npy")):
            vid_id = f"{method}__{p.stem}"
            w = zscore(np.load(p).astype(np.float32))
            waves.append(w)
            stems.append(vid_id)
            if vid_id in dct_lip_lookup:
                mwaves.append(w)
                mdcts.append(dct_lip_lookup[vid_id])
                mstems.append(vid_id)
        fake[method] = {
            "waves":         np.stack(waves),
            "stems":         stems,
            "matched_w":     np.stack(mwaves) if mwaves else np.zeros((0, 160), np.float32),
            "matched_d":     np.stack(mdcts)  if mdcts  else np.zeros((0, 64),  np.float32),
            "matched_stems": mstems,
        }
        print(f"    {cat}/{method}: {len(waves)} waves, {len(mwaves)} matched")

    print("  Preloading real waveforms...")
    real_waves, real_stems = [], []
    real_mwaves, real_mdcts, real_mstems = [], [], []
    for source in ("Celeb-real", "YouTube-real"):
        src_dir = CELEB_WAVE / source
        for p in sorted(src_dir.glob("*.npy")):
            vid_id = p.stem
            stem   = re.sub(r'_w\d+$', '', vid_id)
            w = zscore(np.load(p).astype(np.float32))
            real_waves.append(w)
            real_stems.append(stem)
            if vid_id in dct_lip_lookup:
                real_mwaves.append(w)
                real_mdcts.append(dct_lip_lookup[vid_id])
                real_mstems.append(stem)

    real = {
        "waves":         np.stack(real_waves),
        "stems":         real_stems,
        "matched_w":     np.stack(real_mwaves) if real_mwaves else np.zeros((0, 160), np.float32),
        "matched_d":     np.stack(real_mdcts)  if real_mdcts  else np.zeros((0, 64),  np.float32),
        "matched_stems": real_mstems,
    }
    print(f"    Real: {len(real_waves)} waves, {len(real_mwaves)} matched")
    return fake, real


# ── LOMO fold builders ────────────────────────────────────────────────────────

def build_train(held_out, fake, real, dct_mode):
    """Build training arrays excluding held_out method."""
    train_methods = [m for m in ALL_METHODS if m != held_out]

    if dct_mode == "wave":
        fw = np.concatenate([fake[m]["waves"] for m in train_methods])
        fl = np.ones(len(fw), dtype=np.float32)
        rw = real["waves"]
        rl = np.zeros(len(rw), dtype=np.float32)
        waves  = np.concatenate([fw, rw])
        labels = np.concatenate([fl, rl])
        return waves, None, labels, None

    # DCT or Concat: use matched intersection
    fw = np.concatenate([fake[m]["matched_w"] for m in train_methods])
    fd = np.concatenate([fake[m]["matched_d"] for m in train_methods])
    fl = np.ones(len(fw), dtype=np.float32)
    rw = real["matched_w"]
    rd = real["matched_d"]
    rl = np.zeros(len(rw), dtype=np.float32)

    waves  = np.concatenate([fw, rw])
    dcts   = np.concatenate([fd, rd])
    labels = np.concatenate([fl, rl])

    scaler = StandardScaler()
    dcts   = scaler.fit_transform(dcts).astype(np.float32)
    return waves, dcts, labels, scaler


def build_test(held_out, fake, real, dct_mode, scaler):
    """Build test arrays: held_out fakes vs all reals."""
    if dct_mode == "wave":
        fw = fake[held_out]["waves"]
        fs = fake[held_out]["stems"]
        rw = real["waves"]
        rs = real["stems"]
        waves  = np.concatenate([fw, rw])
        stems  = fs + rs
        labels = np.concatenate([np.ones(len(fw)), np.zeros(len(rw))]).astype(np.float32)
        return waves, None, labels, stems

    fw = fake[held_out]["matched_w"]
    fd = scaler.transform(fake[held_out]["matched_d"]) if len(fake[held_out]["matched_d"]) else fake[held_out]["matched_d"]
    fs = fake[held_out]["matched_stems"]
    rw = real["matched_w"]
    rd = scaler.transform(real["matched_d"]) if len(real["matched_d"]) else real["matched_d"]
    rs = real["matched_stems"]

    waves  = np.concatenate([fw, rw])
    dcts   = np.concatenate([fd, rd]).astype(np.float32)
    stems  = fs + rs
    labels = np.concatenate([np.ones(len(fw)), np.zeros(len(rw))]).astype(np.float32)
    return waves, dcts, labels, stems


# ── Training & evaluation ─────────────────────────────────────────────────────

def train_model(model, waves, dcts, labels, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_fake = int(labels.sum())
    n_real = int((labels == 0).sum())
    pos_w  = torch.tensor([n_real / max(n_fake, 1)], device=DEVICE)
    crit   = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt    = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    W = torch.from_numpy(waves)
    D = torch.from_numpy(dcts) if dcts is not None else torch.zeros(len(waves), 64)
    L = torch.from_numpy(labels)
    loader = DataLoader(TensorDataset(W, D, L), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model.train()
    for _ in range(30):
        for wb, db, lb in loader:
            wb, db, lb = wb.to(DEVICE), db.to(DEVICE), lb.to(DEVICE)
            opt.zero_grad()
            crit(model(wb, db), lb).backward()
            opt.step()
    return model


def eval_model(model, waves, dcts, labels, stems):
    model.eval()
    W = torch.from_numpy(waves).to(DEVICE)
    D = (torch.from_numpy(dcts).to(DEVICE)
         if dcts is not None else torch.zeros(len(waves), 64, device=DEVICE))
    probs = []
    with torch.no_grad():
        for i in range(0, len(W), 512):
            probs.append(torch.sigmoid(model(W[i:i+512], D[i:i+512])).cpu().numpy())
    probs = np.concatenate(probs)
    df = pd.DataFrame({"stem": stems, "prob": probs, "label": labels})
    dv = df.groupby("stem").agg({"prob": "mean", "label": "first"}).reset_index()
    if dv["label"].nunique() < 2:
        return float("nan")
    return float(roc_auc_score(dv["label"], dv["prob"]))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    today    = datetime.now().strftime("%-m_%d_%Y")
    out_dir  = DATA_ROOT / "results" / today
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "lomo_benchmark.json"

    print("=" * 72)
    print("  LOMO BENCHMARK — Leave-One-Method-Out on Celeb-DF-v3")
    print("=" * 72)
    print(f"  Device:  {DEVICE}")
    print(f"  Methods: {len(ALL_METHODS)}")
    print(f"  Seeds:   {SEEDS}")
    print(f"  Output:  {out_path}")

    # Load DCT lookup
    print("\n  Loading DCT features...")
    lip_df = pd.read_csv(DATA_ROOT / "dct_celebdf_lip.csv")
    dct_lip_lookup = {row["video_id"]: row[DCT_COLS].values.astype(np.float32)
                      for _, row in lip_df.iterrows()}
    print(f"  Lip DCT entries: {len(dct_lip_lookup)}")

    # Preload all waveforms
    t_load = time.time()
    fake, real = preload_all(dct_lip_lookup)
    print(f"  Preload complete in {(time.time()-t_load)/60:.1f} min")

    # Resume
    results = {}
    if out_path.exists():
        with open(out_path) as f:
            results = json.load(f)
        n_done = sum(len(v) for v in results.values())
        print(f"  Resuming — {n_done} (model, method) pairs already done")

    t0_total = time.time()

    for model_name, dct_mode, ModelClass in MODEL_SPECS:
        if model_name not in results:
            results[model_name] = {}

        print(f"\n{'─'*72}")
        print(f"  MODEL: {model_name}  (dct_mode={dct_mode})")
        print(f"{'─'*72}")
        t0_model = time.time()

        for fold_idx, (cat, held_out) in enumerate(METHOD_ORDER):
            if held_out in results[model_name]:
                tag = "FS" if cat=="FaceSwap" else ("FR" if cat=="FaceReenact" else "TF")
                existing = results[model_name][held_out]
                print(f"  [{fold_idx+1:>2}/22] {tag}: {held_out:<18} SKIP  "
                      f"(mean={existing['mean']:.4f})")
                continue

            # Build train arrays once per fold (scaler fits on train data)
            tr_w, tr_d, tr_l, scaler = build_train(held_out, fake, real, dct_mode)
            te_w, te_d, te_l, te_s   = build_test(held_out, fake, real, dct_mode, scaler)

            if te_w is None or len(te_w) == 0:
                print(f"  [{fold_idx+1:>2}/22] {held_out}: no test data — skipping")
                continue

            seed_aucs = []
            for seed in SEEDS:
                torch.manual_seed(seed)
                model = ModelClass().to(DEVICE)
                model = train_model(model, tr_w, tr_d, tr_l, seed)
                auc   = eval_model(model, te_w, te_d, te_l, te_s)
                seed_aucs.append(auc)

            mean_auc = float(np.mean([a for a in seed_aucs if not np.isnan(a)]))
            std_auc  = float(np.std( [a for a in seed_aucs if not np.isnan(a)]))

            results[model_name][held_out] = {
                "mean":      mean_auc,
                "std":       std_auc,
                "seed_aucs": [float(a) for a in seed_aucs],
                "category":  cat,
            }

            # Save after each fold
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

            tag     = "FS" if cat=="FaceSwap" else ("FR" if cat=="FaceReenact" else "TF")
            elapsed = time.time() - t0_model
            remaining_folds = 22 - (fold_idx + 1)
            eta = elapsed / (fold_idx + 1 - sum(
                1 for _, m in METHOD_ORDER[:fold_idx+1]
                if m in results[model_name] and "seed_aucs" not in results[model_name].get(m, {})
            )) * remaining_folds if fold_idx > 0 else 0
            print(f"  [{fold_idx+1:>2}/22] {tag}: {held_out:<18} "
                  f"AUC={mean_auc:.4f}±{std_auc:.4f}  "
                  f"elapsed={elapsed/60:.1f}min")

        # Aggregate AVERAGE for this model
        all_means = [results[model_name][m]["mean"]
                     for _, m in METHOD_ORDER
                     if m in results[model_name] and not np.isnan(results[model_name][m]["mean"])]
        results[model_name]["AVERAGE"] = {
            "mean": float(np.mean(all_means)),
            "std":  float(np.std(all_means)),
        }
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

        print(f"\n  {model_name} AVERAGE: {results[model_name]['AVERAGE']['mean']:.4f}  "
              f"(total {(time.time()-t0_model)/60:.0f} min)")

    # ── Final table ───────────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print(f"  RESULTS TABLE — LOMO benchmark")
    print(f"{'='*72}")
    model_names = [n for n, _, _ in MODEL_SPECS]

    header = f"  {'Method':<22}"
    for mn in model_names:
        header += f" | {mn:>10}"
    header += f" | {'vs Effort':>10}"
    print(header)
    print("  " + "─" * (24 + 14 * len(model_names) + 13))

    for cat, method in METHOD_ORDER:
        tag  = "FS" if cat=="FaceSwap" else ("FR" if cat=="FaceReenact" else "TF")
        row  = f"  {tag}: {method:<19}"
        best = -1
        for mn in model_names:
            v = results.get(mn, {}).get(method, {}).get("mean", float("nan"))
            row += f" | {v:>10.3f}"
            if not np.isnan(v):
                best = max(best, v)
        row += f" | {best - EFFORT:>+10.3f}"
        print(row)

    print("  " + "─" * (24 + 14 * len(model_names) + 13))
    row = f"  {'AVERAGE':<22}"
    for mn in model_names:
        avg = results.get(mn, {}).get("AVERAGE", {}).get("mean", float("nan"))
        row += f" | {avg:>10.3f}"
    print(row)

    print(f"\n{'='*72}")
    print(f"  PROTOCOL COMPARISON")
    print(f"{'='*72}")
    gf = {"rPPG-only": 0.600, "DCT-lip": 0.739, "Concat-lip": 0.734}
    print(f"  {'Protocol':<26} | {'rPPG':>8} | {'DCT-lip':>8} | {'Concat-lip':>10} | Effort")
    print("  " + "─" * 68)
    print(f"  {'GF-eval (train on FS)':<26} | {gf['rPPG-only']:>8.3f} | {gf['DCT-lip']:>8.3f} | {gf['Concat-lip']:>10.3f} | 0.844")
    lomo_vals = []
    for mn in model_names:
        v = results.get(mn, {}).get("AVERAGE", {}).get("mean", float("nan"))
        lomo_vals.append(v)
    row = f"  {'Our protocol (LOMO)':<26}"
    for v in lomo_vals:
        row += f" | {v:>8.3f}" if not np.isnan(v) else f" | {'N/A':>8}"
    row += " | N/A"
    print(row)

    print(f"\n  Total time: {(time.time()-t0_total)/3600:.2f} hr")
    print(f"  Saved → {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
run_final_experiments.py

Exp 1: CelebDF++ → FF++ cross-dataset  (train CelebDF++ ID-split train, test FF++ zero-shot)
Exp 3: FF++      → Celeb-DF-v2        (train FF++ all, test Celeb-DF-v2 zero-shot)
Exp 6: CLIP modality ablation          (CLIP-only / CLIP+rPPG / CLIP+DCT on CelebDF++ ID-split)

Saves:
  data/results/7_29_2026/crossdataset_celebdf_to_ff.json
  data/results/7_29_2026/crossdataset_ff_to_celebdfv2.json
  data/results/7_29_2026/clip_modality_ablation.json
"""

import json
import re
import time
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
DATA_ROOT   = RP.DATA
SRC_ROOT    = RP.SRC
CELEB_WAVE  = DATA_ROOT / "waveforms" / "CelebDF"
FF_WAVE     = DATA_ROOT / "waveforms" / "FaceForensics++"
CELEB_CLIP  = DATA_ROOT / "clip_features" / "celeb"
FF_CLIP_DIR = DATA_ROOT / "clip_features" / "ff"
OUT_DIR     = DATA_ROOT / "results" / "7_29_2026"
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DCT_COLS    = [f"dct_{i}" for i in range(64)]
CLIP_DIM    = 768
SEEDS_5     = [42, 7, 123, 999, 2024]
SEEDS_10    = [42, 7, 123, 999, 2024, 314, 271, 100, 555, 888]

TEST_IDS = {'id0','id4','id6','id11','id13','id16','id23','id27','id54'}
VAL_IDS  = {'id8','id12','id19','id22','id34','id42','id44','id52','id56'}

CELEB_METHOD_CATEGORY = {
    "AniTalker":"TalkingFace","EchoMimic":"TalkingFace","EDTalk":"TalkingFace",
    "FLOAT":"TalkingFace","IP_LAP":"TalkingFace","Real3DPortrait":"TalkingFace","SadTalker":"TalkingFace",
    "BlendFace":"FaceSwap","GHOST":"FaceSwap","HifiFace":"FaceSwap","InSwapper":"FaceSwap",
    "MobileFaceSwap":"FaceSwap","SimSwap":"FaceSwap","UniFace":"FaceSwap","Celeb-DF-v2":"FaceSwap",
    "DaGAN":"FaceReenact","FSRT":"FaceReenact","HyperReenact":"FaceReenact",
    "LIA":"FaceReenact","LivePortrait":"FaceReenact","MCNET":"FaceReenact","TPSMM":"FaceReenact",
}
CELEB_METHOD_ORDER = [
    ("FS","BlendFace"),("FS","Celeb-DF-v2"),("FS","GHOST"),("FS","HifiFace"),
    ("FS","InSwapper"),("FS","MobileFaceSwap"),("FS","SimSwap"),("FS","UniFace"),
    ("FR","DaGAN"),("FR","FSRT"),("FR","HyperReenact"),("FR","LIA"),
    ("FR","LivePortrait"),("FR","MCNET"),("FR","TPSMM"),
    ("TF","AniTalker"),("TF","EchoMimic"),("TF","EDTalk"),("TF","FLOAT"),
    ("TF","IP_LAP"),("TF","Real3DPortrait"),("TF","SadTalker"),
]
CELEB_METHODS = [m for _, m in CELEB_METHOD_ORDER]
FF_METHODS    = ["Deepfakes","Face2Face","FaceSwap","FaceShifter","NeuralTextures"]


# ── Models ────────────────────────────────────────────────────────────────────

class BasicBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dropout=0.0):
        super().__init__()
        self.conv1    = nn.Conv1d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1      = nn.BatchNorm1d(out_ch)
        self.conv2    = nn.Conv1d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2      = nn.BatchNorm1d(out_ch)
        self.drop     = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.shortcut = (nn.Sequential(
                             nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                             nn.BatchNorm1d(out_ch))
                         if stride != 1 or in_ch != out_ch else nn.Identity())
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.drop(F.relu(self.bn2(self.conv2(out))))
        return F.relu(out + self.shortcut(x))

class Waveform1DResNet(nn.Module):
    def __init__(self, dropout=0.3):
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
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc  = nn.Linear(c3, 1)
    def forward(self, w, d=None, c=None):
        x = w.unsqueeze(1)
        x = self.stem(x); x = self.stage1(x); x = self.stage2(x); x = self.stage3(x)
        return self.fc(self.gap(x).squeeze(-1)).squeeze(-1)

class ConcatLip(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.rppg_enc   = nn.Sequential(nn.Linear(160,64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout))
        self.dct_enc    = nn.Sequential(nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Sequential(nn.Linear(128,64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64,1))
    def forward(self, w, d, c=None):
        return self.classifier(torch.cat([self.rppg_enc(w), self.dct_enc(d)], dim=-1)).squeeze(-1)

class FusionB(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.clip_enc      = nn.Sequential(nn.Linear(CLIP_DIM, 256), nn.ReLU(), nn.Dropout(dropout))
        self.rppg_enc      = nn.Sequential(nn.Linear(160, 256),      nn.ReLU(), nn.Dropout(dropout))
        self.dct_enc       = nn.Sequential(nn.Linear(64, 256),       nn.ReLU(), nn.Dropout(dropout))
        self.weight_logits = nn.Linear(3, 3)
        self.classifier    = nn.Sequential(nn.Linear(256,64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64,1))
    def forward(self, w, d, c):
        h_c  = F.normalize(self.clip_enc(c), dim=-1)
        h_w  = F.normalize(self.rppg_enc(w), dim=-1)
        h_d  = F.normalize(self.dct_enc(d),  dim=-1)
        wts  = F.softmax(self.weight_logits(torch.ones(c.size(0),3,device=c.device)), dim=-1)
        h    = wts[:,0:1]*h_c + wts[:,1:2]*h_w + wts[:,2:3]*h_d
        return self.classifier(h).squeeze(-1)

class CLIPOnly(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(CLIP_DIM,256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256,1))
    def forward(self, w, d, c):
        return self.net(c).squeeze(-1)

class CLIPrPPG(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.clip_enc      = nn.Sequential(nn.Linear(CLIP_DIM,256), nn.ReLU(), nn.Dropout(dropout))
        self.rppg_enc      = nn.Sequential(nn.Linear(160,256),      nn.ReLU(), nn.Dropout(dropout))
        self.weight_logits = nn.Linear(2, 2)
        self.classifier    = nn.Sequential(nn.Linear(256,64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64,1))
    def forward(self, w, d, c):
        h_c = F.normalize(self.clip_enc(c), dim=-1)
        h_w = F.normalize(self.rppg_enc(w), dim=-1)
        wts = F.softmax(self.weight_logits(torch.ones(c.size(0),2,device=c.device)), dim=-1)
        h   = wts[:,0:1]*h_c + wts[:,1:2]*h_w
        return self.classifier(h).squeeze(-1)

class CLIPdct(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.clip_enc      = nn.Sequential(nn.Linear(CLIP_DIM,256), nn.ReLU(), nn.Dropout(dropout))
        self.dct_enc       = nn.Sequential(nn.Linear(64,256),       nn.ReLU(), nn.Dropout(dropout))
        self.weight_logits = nn.Linear(2, 2)
        self.classifier    = nn.Sequential(nn.Linear(256,64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64,1))
    def forward(self, w, d, c):
        h_c = F.normalize(self.clip_enc(c), dim=-1)
        h_d = F.normalize(self.dct_enc(d),  dim=-1)
        wts = F.softmax(self.weight_logits(torch.ones(c.size(0),2,device=c.device)), dim=-1)
        h   = wts[:,0:1]*h_c + wts[:,1:2]*h_d
        return self.classifier(h).squeeze(-1)

MODEL_MAKERS = {
    "rppg":      lambda: Waveform1DResNet(),
    "concat":    lambda: ConcatLip(),
    "fusion_b":  lambda: FusionB(),
    "clip_only": lambda: CLIPOnly(),
    "clip_rppg": lambda: CLIPrPPG(),
    "clip_dct":  lambda: CLIPdct(),
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def zscore(w):
    return (w - w.mean()) / (w.std() + 1e-6)

def source_id(stem):
    first = stem.split('_')[0]
    return first if first.startswith('id') else None

def split_of(stem):
    sid = source_id(stem)
    if sid is None:      return 'train'
    if sid in TEST_IDS:  return 'test'
    if sid in VAL_IDS:   return 'val'
    return 'train'

def video_auc(model, waves, dcts, clips, labels, stems):
    model.eval()
    probs = []
    W = torch.from_numpy(waves).to(DEVICE)
    D = torch.from_numpy(dcts).to(DEVICE)
    C = torch.from_numpy(clips).to(DEVICE)
    with torch.no_grad():
        for i in range(0, len(W), 256):
            logits = model(W[i:i+256], D[i:i+256], C[i:i+256])
            probs.append(torch.sigmoid(logits).cpu().numpy())
    probs = np.concatenate(probs)
    df = pd.DataFrame({"stem": stems, "prob": probs, "label": labels})
    dv = df.groupby("stem").agg({"prob":"mean","label":"first"}).reset_index()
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
    best_auc, best_state, no_improve = -1.0, None, 0
    for ep in range(n_epochs):
        model.train()
        for wb, db, cb, lb in loader:
            wb, db, cb, lb = wb.to(DEVICE), db.to(DEVICE), cb.to(DEVICE), lb.to(DEVICE)
            opt.zero_grad()
            crit(model(wb, db, cb), lb).backward()
            opt.step()
        val_auc = video_auc(model, va_w, va_d, va_c, va_l, va_s)
        if np.isnan(val_auc) or val_auc > best_auc:
            if not np.isnan(val_auc):
                best_auc = val_auc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model, best_auc

def train_fixed_epochs(model, tr_w, tr_d, tr_c, tr_l, seed, n_epochs=30, lr=1e-3):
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
    model.train()
    for _ in range(n_epochs):
        for wb, db, cb, lb in loader:
            wb, db, cb, lb = wb.to(DEVICE), db.to(DEVICE), cb.to(DEVICE), lb.to(DEVICE)
            opt.zero_grad()
            crit(model(wb, db, cb), lb).backward()
            opt.step()
    return model

def concat_dict(*dicts):
    """Concatenate arrays from multiple split-dicts along axis 0."""
    out = {}
    for k in ("waves","dcts","clips","stems"):
        parts = [d[k] for d in dicts if len(d.get("stems",[])) > 0]
        if k == "stems":
            out[k] = [s for d in dicts for s in d.get(k,[])]
        else:
            out[k] = np.concatenate(parts) if parts else np.zeros((0,) + dicts[0][k].shape[1:], np.float32)
    return out


# ── CelebDF++ data loading ────────────────────────────────────────────────────

def build_celeb_lookups():
    print("  Loading CelebDF++ DCT features...")
    df  = pd.read_csv(DATA_ROOT / "dct_celebdf_lip.csv")
    dct = {row["video_id"]: row[DCT_COLS].values.astype(np.float32) for _, row in df.iterrows()}
    print(f"    {len(dct)} entries")

    print("  Loading CelebDF++ CLIP features...")
    clip = {}
    # Fakes: clip_features/celeb/{cat}/{method}/{stem}.npy → key = "{method}__{stem}"
    for cat_dir in CELEB_CLIP.iterdir():
        for method_dir in cat_dir.iterdir():
            for p in method_dir.glob("*.npy"):
                clip[f"{method_dir.name}__{p.stem}"] = np.load(p).astype(np.float32)
    # Real: clip_features/celeb/{Celeb-real,YouTube-real}/{stem}.npy → key = base_id (no _w{k})
    for src in ("Celeb-real","YouTube-real"):
        for p in (CELEB_CLIP / src).glob("*.npy"):
            clip[p.stem] = np.load(p).astype(np.float32)
    print(f"    {len(clip)} entries")
    return dct, clip

def load_celeb_split(celeb_dct, celeb_clip):
    """Return fake[method][split] and real[split] dicts with waves/dcts/clips/stems."""
    print("  Loading CelebDF++ fakes by identity split...")
    fake = {}
    for method, cat in CELEB_METHOD_CATEGORY.items():
        splits = {sp: {"waves":[],"dcts":[],"clips":[],"stems":[]} for sp in ("train","val","test")}
        wave_dir = CELEB_WAVE / cat / method
        if not wave_dir.exists():
            print(f"    WARNING: {wave_dir} not found")
            fake[method] = {sp: {"waves":np.zeros((0,160),np.float32),"dcts":np.zeros((0,64),np.float32),
                                 "clips":np.zeros((0,CLIP_DIM),np.float32),"stems":[]} for sp in ("train","val","test")}
            continue
        for p in sorted(wave_dir.glob("*.npy")):
            vid = f"{method}__{p.stem}"
            d   = celeb_dct.get(vid)
            c   = celeb_clip.get(vid)
            if d is None or c is None: continue
            sp  = split_of(p.stem)
            splits[sp]["waves"].append(zscore(np.load(p).astype(np.float32)))
            splits[sp]["dcts"].append(d); splits[sp]["clips"].append(c)
            splits[sp]["stems"].append(vid)
        fake[method] = {}
        for sp in ("train","val","test"):
            it = splits[sp]
            n  = len(it["waves"])
            fake[method][sp] = {
                "waves": np.stack(it["waves"]) if n else np.zeros((0,160),np.float32),
                "dcts":  np.stack(it["dcts"])  if n else np.zeros((0,64), np.float32),
                "clips": np.stack(it["clips"]) if n else np.zeros((0,CLIP_DIM),np.float32),
                "stems": it["stems"],
            }
        cts = {sp: len(splits[sp]["waves"]) for sp in ("train","val","test")}
        print(f"    {method}: train={cts['train']} val={cts['val']} test={cts['test']}")

    print("  Loading CelebDF++ real by identity split...")
    real = {sp: {"waves":[],"dcts":[],"clips":[],"stems":[]} for sp in ("train","val","test")}
    for src in ("Celeb-real","YouTube-real"):
        src_dir = CELEB_WAVE / src
        if not src_dir.exists(): continue
        for p in sorted(src_dir.glob("*.npy")):
            base = re.sub(r'_w\d+$', '', p.stem)  # strip window suffix
            d    = celeb_dct.get(p.stem)            # DCT keyed by full stem (with _wk)
            c    = celeb_clip.get(base)             # CLIP keyed by base_id
            if d is None or c is None: continue
            sp   = split_of(base)
            real[sp]["waves"].append(zscore(np.load(p).astype(np.float32)))
            real[sp]["dcts"].append(d); real[sp]["clips"].append(c)
            real[sp]["stems"].append(base)
    for sp in ("train","val","test"):
        it = real[sp]; n = len(it["waves"])
        real[sp] = {
            "waves": np.stack(it["waves"]) if n else np.zeros((0,160),np.float32),
            "dcts":  np.stack(it["dcts"])  if n else np.zeros((0,64), np.float32),
            "clips": np.stack(it["clips"]) if n else np.zeros((0,CLIP_DIM),np.float32),
            "stems": it["stems"],
        }
        print(f"    Real {sp}: {n} windows")
    return fake, real


def assemble_celeb_split(methods, fake, real, split, scaler=None):
    """Concatenate all methods and real for a given split; fit or apply scaler."""
    wl, dl, cl, ll, sl = [], [], [], [], []
    for m in methods:
        n = len(fake[m][split]["stems"])
        if n == 0: continue
        wl.append(fake[m][split]["waves"]); dl.append(fake[m][split]["dcts"])
        cl.append(fake[m][split]["clips"]); ll.append(np.ones(n, np.float32))
        sl.extend(fake[m][split]["stems"])
    rn = len(real[split]["stems"])
    if rn:
        wl.append(real[split]["waves"]); dl.append(real[split]["dcts"])
        cl.append(real[split]["clips"]); ll.append(np.zeros(rn, np.float32))
        sl.extend(real[split]["stems"])
    W = np.concatenate(wl) if wl else np.zeros((0,160),np.float32)
    D = np.concatenate(dl) if dl else np.zeros((0,64), np.float32)
    C = np.concatenate(cl) if cl else np.zeros((0,CLIP_DIM),np.float32)
    L = np.concatenate(ll) if ll else np.zeros(0, np.float32)
    if scaler is None:
        scaler = StandardScaler()
        Ds = scaler.fit_transform(D).astype(np.float32)
    else:
        Ds = scaler.transform(D).astype(np.float32)
    return W, Ds, C, L, sl, scaler


# ── FF++ data loading ─────────────────────────────────────────────────────────

def build_ff_lookups():
    print("  Loading FF++ DCT features...")
    df  = pd.read_csv(DATA_ROOT / "dct_ff_lip.csv")
    dct = {row["video_id"]: row[DCT_COLS].values.astype(np.float32) for _, row in df.iterrows()}
    print(f"    {len(dct)} entries")

    print("  Loading FF++ CLIP features...")
    clip = {}
    for m in FF_METHODS:
        for p in (FF_CLIP_DIR / m).glob("*.npy"):
            clip[f"{m}__{p.stem}"] = np.load(p).astype(np.float32)
    for p in (FF_CLIP_DIR / "original").glob("*.npy"):
        clip[f"original__{p.stem}"] = np.load(p).astype(np.float32)
    print(f"    {len(clip)} entries")
    return dct, clip

def load_ff(ff_dct, ff_clip):
    """Return ff_fake[method] and ff_real dicts."""
    print("  Loading FF++ fakes...")
    ff_fake = {}
    for method in FF_METHODS:
        waves, dcts, clips, stems = [], [], [], []
        for p in sorted((FF_WAVE / method).glob("*.npy")):
            stem = p.stem           # "Deepfakes__000_003"
            d    = ff_dct.get(stem)
            c    = ff_clip.get(stem)
            if d is None or c is None: continue
            raw = stem.split("__", 1)[1]   # "000_003"  (group stem)
            waves.append(zscore(np.load(p).astype(np.float32)))
            dcts.append(d); clips.append(c); stems.append(raw)
        n = len(waves)
        ff_fake[method] = {
            "waves": np.stack(waves) if n else np.zeros((0,160),np.float32),
            "dcts":  np.stack(dcts)  if n else np.zeros((0,64), np.float32),
            "clips": np.stack(clips) if n else np.zeros((0,CLIP_DIM),np.float32),
            "stems": stems,
        }
        print(f"    FF++/{method}: {n}")

    print("  Loading FF++ real...")
    rw, rd, rc, rs = [], [], [], []
    for p in sorted((FF_WAVE / "original").glob("*.npy")):
        base = re.sub(r'_w\d+$', '', p.stem)   # "original__000"
        src  = base.split("__", 1)[1]           # "000"  (group stem)
        d    = ff_dct.get(base)
        c    = ff_clip.get(f"original__{src}")
        if d is None or c is None: continue
        rw.append(zscore(np.load(p).astype(np.float32)))
        rd.append(d); rc.append(c); rs.append(src)
    n = len(rw)
    ff_real = {
        "waves": np.stack(rw) if n else np.zeros((0,160),np.float32),
        "dcts":  np.stack(rd) if n else np.zeros((0,64), np.float32),
        "clips": np.stack(rc) if n else np.zeros((0,CLIP_DIM),np.float32),
        "stems": rs,
    }
    print(f"    FF++ real: {n} windows")
    return ff_fake, ff_real


def assemble_ff_all(ff_fake, ff_real, scaler=None):
    """Build combined FF++ train arrays (all methods + real)."""
    wl, dl, cl, ll, sl = [], [], [], [], []
    for m in FF_METHODS:
        n = len(ff_fake[m]["stems"])
        if n == 0: continue
        wl.append(ff_fake[m]["waves"]); dl.append(ff_fake[m]["dcts"])
        cl.append(ff_fake[m]["clips"]); ll.append(np.ones(n, np.float32))
        sl.extend([f"{m}__{s}" for s in ff_fake[m]["stems"]])
    rn = len(ff_real["stems"])
    if rn:
        wl.append(ff_real["waves"]); dl.append(ff_real["dcts"])
        cl.append(ff_real["clips"]); ll.append(np.zeros(rn, np.float32))
        sl.extend(ff_real["stems"])
    W = np.concatenate(wl); D = np.concatenate(dl)
    C = np.concatenate(cl); L = np.concatenate(ll)
    if scaler is None:
        scaler = StandardScaler(); Ds = scaler.fit_transform(D).astype(np.float32)
    else:
        Ds = scaler.transform(D).astype(np.float32)
    return W, Ds, C, L, sl, scaler


def assemble_ff_test_method(method, ff_fake, ff_real, scaler):
    """One FF++ method vs all FF++ real for testing."""
    nf = len(ff_fake[method]["stems"]); nr = len(ff_real["stems"])
    W  = np.concatenate([ff_fake[method]["waves"], ff_real["waves"]])
    D  = np.concatenate([ff_fake[method]["dcts"],  ff_real["dcts"]])
    C  = np.concatenate([ff_fake[method]["clips"], ff_real["clips"]])
    L  = np.concatenate([np.ones(nf,np.float32), np.zeros(nr,np.float32)])
    S  = ff_fake[method]["stems"] + ff_real["stems"]
    return W, scaler.transform(D).astype(np.float32), C, L, S


def assemble_cdfv2_test(fake, real, scaler):
    """All Celeb-DF-v2 videos (all splits) vs all Celeb real (all splits)."""
    # Celeb-DF-v2 fakes: concatenate train+val+test splits
    wl, dl, cl, sl = [], [], [], []
    for sp in ("train","val","test"):
        n = len(fake["Celeb-DF-v2"][sp]["stems"])
        if n == 0: continue
        wl.append(fake["Celeb-DF-v2"][sp]["waves"])
        dl.append(fake["Celeb-DF-v2"][sp]["dcts"])
        cl.append(fake["Celeb-DF-v2"][sp]["clips"])
        sl.extend(fake["Celeb-DF-v2"][sp]["stems"])
    nf = sum(len(fake["Celeb-DF-v2"][sp]["stems"]) for sp in ("train","val","test"))

    # All real across splits
    rwl, rdl, rcl, rsl = [], [], [], []
    for sp in ("train","val","test"):
        n = len(real[sp]["stems"])
        if n == 0: continue
        rwl.append(real[sp]["waves"]); rdl.append(real[sp]["dcts"])
        rcl.append(real[sp]["clips"]); rsl.extend(real[sp]["stems"])
    nr = len(rsl)

    W = np.concatenate(wl + rwl); D = np.concatenate(dl + rdl)
    C = np.concatenate(cl + rcl)
    L = np.concatenate([np.ones(nf,np.float32), np.zeros(nr,np.float32)])
    S = sl + rsl
    return W, scaler.transform(D).astype(np.float32), C, L, S


# ── Experiment 1: CelebDF++ → FF++ ───────────────────────────────────────────

MODELS_EXP1 = [
    ("rppg",     "rPPG-only 1D ResNet"),
    ("concat",   "rPPG+DCT Concat-lip"),
    ("fusion_b", "CLIP+rPPG+DCT FusionB"),
]

def run_exp1(celeb_fake, celeb_real, ff_fake, ff_real):
    print()
    print("=" * 80)
    print("  Experiment 1: CelebDF++ → FF++ Cross-Dataset (5 seeds)")
    print("=" * 80)

    results = {}
    t0 = time.time()

    for mtype, mname in MODELS_EXP1:
        print(f"\n  Model: {mname}")
        seed_aucs = {m: [] for m in FF_METHODS}  # method → list of per-seed AUCs

        for seed in SEEDS_5:
            # Build CelebDF++ train/val (fit scaler on train DCT)
            tr_w, tr_d, tr_c, tr_l, tr_s, scaler = assemble_celeb_split(
                CELEB_METHODS, celeb_fake, celeb_real, "train", scaler=None)
            va_w, va_d, va_c, va_l, va_s, _ = assemble_celeb_split(
                CELEB_METHODS, celeb_fake, celeb_real, "val", scaler=scaler)

            model = MODEL_MAKERS[mtype]().to(DEVICE)
            model, val_auc = train_with_early_stop(
                model, tr_w, tr_d, tr_c, tr_l, va_w, va_d, va_c, va_l, va_s,
                seed=seed)

            # Test on each FF++ method
            per_method = {}
            for m in FF_METHODS:
                te_w, te_d, te_c, te_l, te_s = assemble_ff_test_method(m, ff_fake, ff_real, scaler)
                per_method[m] = video_auc(model, te_w, te_d, te_c, te_l, te_s)
                seed_aucs[m].append(per_method[m])

            avg = np.nanmean(list(per_method.values()))
            elapsed = (time.time() - t0) / 60
            print(f"    seed={seed:4d}  val_AUC={val_auc:.4f}  FF++_avg={avg:.4f}  {elapsed:.1f}min")

        # Aggregate across seeds
        results[mtype] = {
            "name": mname,
            "per_method": {m: {"mean": float(np.nanmean(seed_aucs[m])),
                               "std":  float(np.nanstd(seed_aucs[m])),
                               "seeds": [float(x) for x in seed_aucs[m]]}
                           for m in FF_METHODS},
        }

    # Print table
    print()
    print("  " + "=" * 70)
    print("  Exp 1: CelebDF++ → FF++ Cross-Dataset AUC (5 seeds)")
    print("  " + "=" * 70)
    hdr = f"  {'FF++ Method':<24}" + "".join(f"| {n[0]:<17}" for _, n in MODELS_EXP1)
    print(hdr); print("  " + "-" * 70)
    for m in FF_METHODS:
        row = f"  {m:<24}"
        for mtype, _ in MODELS_EXP1:
            r = results[mtype]["per_method"][m]
            row += f"| {r['mean']:.3f}±{r['std']:.3f}      "
        print(row)
    print("  " + "-" * 70)
    for mtype, mname in MODELS_EXP1:
        avgs = [results[mtype]["per_method"][m]["mean"] for m in FF_METHODS]
        stds = [results[mtype]["per_method"][m]["std"]  for m in FF_METHODS]
        print(f"  {'OVERALL ' + mname:<24}  {np.mean(avgs):.3f}±{np.mean(stds):.3f}")
    print()

    out = OUT_DIR / "crossdataset_celebdf_to_ff.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved → {out}")
    return results


# ── Experiment 3: FF++ → Celeb-DF-v2 ─────────────────────────────────────────

MODELS_EXP3 = [
    ("rppg",     "rPPG-only 1D ResNet"),
    ("concat",   "rPPG+DCT Concat-lip"),
    ("fusion_b", "CLIP+rPPG+DCT FusionB"),
]

def run_exp3(celeb_fake, celeb_real, ff_fake, ff_real):
    print()
    print("=" * 80)
    print("  Experiment 3: FF++ → Celeb-DF-v2 Cross-Dataset (10 seeds)")
    print("  Reference: Xception 0.736 | Face X-ray 0.874 | Effort/CLIP 0.956")
    print("=" * 80)

    results = {}
    t0 = time.time()

    for mtype, mname in MODELS_EXP3:
        print(f"\n  Model: {mname}")
        seed_aucs = []

        for seed in SEEDS_10:
            # Build FF++ train arrays (fit scaler on FF++ DCT)
            tr_w, tr_d, tr_c, tr_l, tr_s, scaler = assemble_ff_all(ff_fake, ff_real, scaler=None)

            model = MODEL_MAKERS[mtype]().to(DEVICE)
            train_fixed_epochs(model, tr_w, tr_d, tr_c, tr_l, seed=seed)

            # Test on Celeb-DF-v2 (apply FF++ scaler to CelebDF++ DCT)
            te_w, te_d, te_c, te_l, te_s = assemble_cdfv2_test(celeb_fake, celeb_real, scaler)
            auc = video_auc(model, te_w, te_d, te_c, te_l, te_s)
            seed_aucs.append(auc)

            elapsed = (time.time() - t0) / 60
            print(f"    seed={seed:4d}  Celeb-DF-v2 AUC={auc:.4f}  {elapsed:.1f}min")

        results[mtype] = {
            "name": mname,
            "mean": float(np.nanmean(seed_aucs)),
            "std":  float(np.nanstd(seed_aucs)),
            "seeds": [float(x) for x in seed_aucs],
        }

    # Print table
    print()
    print("  " + "=" * 60)
    print("  Exp 3: FF++ → Celeb-DF-v2 AUC (10 seeds)")
    print("  " + "=" * 60)
    print(f"  {'Model':<28} | AUC           | vs prior work")
    print("  " + "-" * 60)
    refs = {"rppg":"—", "concat":"—", "fusion_b":"Effort 0.956"}
    for mtype, mname in MODELS_EXP3:
        r = results[mtype]
        print(f"  {mname:<28} | {r['mean']:.3f}±{r['std']:.3f}   | {refs[mtype]}")
    print()
    print("  Reference (prior work):")
    print("    Xception              | 0.736")
    print("    Face X-ray            | 0.874")
    print("    Effort/CLIP           | 0.956")
    print()

    out = OUT_DIR / "crossdataset_ff_to_celebdfv2.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved → {out}")
    return results


# ── Experiment 6: CLIP modality ablation ─────────────────────────────────────

MODELS_EXP6 = [
    ("clip_only", "CLIP only"),
    ("clip_rppg", "CLIP+rPPG"),
    ("clip_dct",  "CLIP+DCT"),
]

# Per-method results for CLIP+rPPG+DCT FusionB from clip_identity_split.json
FUSIONB_REF = {
    "BlendFace":(0.988,0.003),"Celeb-DF-v2":(0.916,0.014),"GHOST":(0.973,0.006),
    "HifiFace":(0.962,0.008),"InSwapper":(0.976,0.006),"MobileFaceSwap":(0.930,0.018),
    "SimSwap":(0.973,0.011),"UniFace":(0.967,0.007),
    "DaGAN":(0.966,0.011),"FSRT":(0.989,0.010),"HyperReenact":(0.991,0.004),
    "LIA":(0.968,0.013),"LivePortrait":(0.846,0.022),"MCNET":(0.966,0.011),"TPSMM":(0.971,0.011),
    "AniTalker":(0.968,0.014),"EchoMimic":(0.920,0.036),"EDTalk":(0.972,0.014),
    "FLOAT":(0.927,0.029),"IP_LAP":(0.906,0.015),"Real3DPortrait":(0.997,0.003),"SadTalker":(0.932,0.020),
}

def eval_per_method_celeb(model, fake, real, split, scaler):
    per = {}
    r_w = real[split]["waves"]; r_d = scaler.transform(real[split]["dcts"]).astype(np.float32)
    r_c = real[split]["clips"]; r_l = np.zeros(len(r_w), np.float32); r_s = real[split]["stems"]
    for cat, method in CELEB_METHOD_ORDER:
        n = len(fake[method][split]["stems"])
        if n == 0: per[method] = float("nan"); continue
        f_w = fake[method][split]["waves"]
        f_d = scaler.transform(fake[method][split]["dcts"]).astype(np.float32)
        f_c = fake[method][split]["clips"]
        f_l = np.ones(n, np.float32)
        f_s = fake[method][split]["stems"]
        W = np.concatenate([f_w, r_w]); D = np.concatenate([f_d, r_d])
        C = np.concatenate([f_c, r_c]); L = np.concatenate([f_l, r_l])
        S = f_s + r_s
        per[method] = video_auc(model, W, D, C, L, S)
    return per

def run_exp6(celeb_fake, celeb_real):
    print()
    print("=" * 80)
    print("  Experiment 6: CLIP Modality Ablation on CelebDF++ ID-Split")
    print("=" * 80)

    results = {}

    # ── Sanity check: seed=42, CLIP-only ──────────────────────────────────────
    print("\n  [Sanity check] CLIP-only, seed=42")
    tr_w, tr_d, tr_c, tr_l, tr_s, sc42 = assemble_celeb_split(
        CELEB_METHODS, celeb_fake, celeb_real, "train", scaler=None)
    va_w, va_d, va_c, va_l, va_s, _ = assemble_celeb_split(
        CELEB_METHODS, celeb_fake, celeb_real, "val", scaler=sc42)

    m42 = MODEL_MAKERS["clip_only"]().to(DEVICE)
    m42, val42 = train_with_early_stop(
        m42, tr_w, tr_d, tr_c, tr_l, va_w, va_d, va_c, va_l, va_s, seed=42)

    per42 = eval_per_method_celeb(m42, celeb_fake, celeb_real, "test", sc42)
    leakage_flag = False
    for method, auc in per42.items():
        if not np.isnan(auc) and auc > 0.99:
            print(f"    FLAG: {method} AUC={auc:.4f} > 0.99 — potential identity leakage!")
            leakage_flag = True
    if not leakage_flag:
        print(f"    PASS — no method > 0.99 (val_AUC={val42:.4f})")

    # Print sanity per-method table
    print(f"\n  CLIP-only sanity (seed=42) per-method:")
    for cat, m in CELEB_METHOD_ORDER:
        auc = per42.get(m, float("nan"))
        flag = " ← FLAG" if (not np.isnan(auc) and auc > 0.99) else ""
        print(f"    {cat}: {m:<24} AUC={auc:.4f}{flag}")
    avg42 = np.nanmean(list(per42.values()))
    print(f"    Overall (seed=42): {avg42:.4f}")

    print("\n  Proceeding with full 5-seed run for all ablation models...\n")

    # ── Full runs ──────────────────────────────────────────────────────────────
    t0 = time.time()
    for mtype, mname in MODELS_EXP6:
        print(f"\n  Model: {mname}")
        seed_per_method = {m: [] for _, m in CELEB_METHOD_ORDER}
        seed_avgs = []

        for seed in SEEDS_5:
            tr_w, tr_d, tr_c, tr_l, tr_s, scaler = assemble_celeb_split(
                CELEB_METHODS, celeb_fake, celeb_real, "train", scaler=None)
            va_w, va_d, va_c, va_l, va_s, _ = assemble_celeb_split(
                CELEB_METHODS, celeb_fake, celeb_real, "val", scaler=scaler)

            model = MODEL_MAKERS[mtype]().to(DEVICE)
            model, val_auc = train_with_early_stop(
                model, tr_w, tr_d, tr_c, tr_l, va_w, va_d, va_c, va_l, va_s, seed=seed)

            per = eval_per_method_celeb(model, celeb_fake, celeb_real, "test", scaler)
            avg = np.nanmean(list(per.values()))
            seed_avgs.append(avg)
            for _, method in CELEB_METHOD_ORDER:
                seed_per_method[method].append(per.get(method, float("nan")))

            elapsed = (time.time() - t0) / 60
            print(f"    seed={seed:4d}  val_AUC={val_auc:.4f}  test_avg={avg:.4f}  {elapsed:.1f}min")

        results[mtype] = {
            "name": mname,
            "per_method": {
                m: {"mean": float(np.nanmean(seed_per_method[m])),
                    "std":  float(np.nanstd(seed_per_method[m])),
                    "seeds": [float(x) for x in seed_per_method[m]]}
                for _, m in CELEB_METHOD_ORDER
            },
            "overall_mean": float(np.nanmean(seed_avgs)),
            "overall_std":  float(np.nanstd(seed_avgs)),
        }

    # Print ablation table
    cat_abbr = {"FS":"FaceSwap","FR":"FaceReenact","TF":"TalkingFace"}
    model_cols = MODELS_EXP6 + [("fusion_b", "CLIP+rPPG+DCT")]
    col_w = 15

    print()
    print("  " + "=" * 100)
    print("  Exp 6: CLIP Modality Ablation on CelebDF++ Identity-Split (5 seeds)")
    print("  " + "=" * 100)
    hdr = f"  {'Method':<26}"
    for _, mname in model_cols:
        hdr += f"| {mname:<{col_w}}"
    print(hdr); print("  " + "-" * 100)

    prev_cat = None
    for cat, method in CELEB_METHOD_ORDER:
        if prev_cat and prev_cat != cat:
            print("  " + "-" * 100)
        prev_cat = cat
        row = f"  {cat}: {method:<22}"
        for mtype, _ in MODELS_EXP6:
            r = results[mtype]["per_method"][method]
            row += f"| {r['mean']:.3f}±{r['std']:.3f}   "
        # FusionB reference
        ref = FUSIONB_REF.get(method, (float("nan"), float("nan")))
        row += f"| {ref[0]:.3f}±{ref[1]:.3f}   "
        print(row)

    print("  " + "-" * 100)
    # Category averages
    for cat_short, cat_full in [("FS","FaceSwap"),("FR","FaceReenact"),("TF","TalkingFace")]:
        cat_methods = [m for c, m in CELEB_METHOD_ORDER if c == cat_short]
        row = f"  {cat_short + ' avg':<26}"
        for mtype, _ in MODELS_EXP6:
            avgs = [results[mtype]["per_method"][m]["mean"] for m in cat_methods]
            row += f"| {np.nanmean(avgs):.3f}           "
        # FusionB cat avg
        ref_avgs = [FUSIONB_REF[m][0] for m in cat_methods if m in FUSIONB_REF]
        row += f"| {np.nanmean(ref_avgs):.3f}           "
        print(row)

    print("  " + "-" * 100)
    row = f"  {'OVERALL':<26}"
    for mtype, _ in MODELS_EXP6:
        r = results[mtype]
        row += f"| {r['overall_mean']:.3f}±{r['overall_std']:.3f}   "
    all_ref = [FUSIONB_REF[m][0] for _, m in CELEB_METHOD_ORDER if m in FUSIONB_REF]
    row += f"| 0.955±0.035    "
    print(row)
    print()

    out = OUT_DIR / "clip_modality_ablation.json"
    results_full = {"ablation": results}
    with open(out, "w") as f:
        json.dump(results_full, f, indent=2)
    print(f"  Saved → {out}")
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}")
    print(f"Output: {OUT_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_total = time.time()

    # ── Load CelebDF++ data (shared by Exp 1, 3, 6) ──────────────────────────
    print("\n[Data] Loading CelebDF++ lookups...")
    celeb_dct, celeb_clip = build_celeb_lookups()

    print("\n[Data] Partitioning CelebDF++ by identity split...")
    celeb_fake, celeb_real = load_celeb_split(celeb_dct, celeb_clip)
    cdf2_total = sum(len(celeb_fake["Celeb-DF-v2"][sp]["stems"]) for sp in ("train","val","test"))
    print(f"  Celeb-DF-v2 total windows (Exp 3 test): {cdf2_total}")

    # ── Load FF++ data (Exp 1 test + Exp 3 train) ────────────────────────────
    print("\n[Data] Loading FF++ lookups...")
    ff_dct, ff_clip = build_ff_lookups()

    print("\n[Data] Loading FF++ waveforms...")
    ff_fake, ff_real = load_ff(ff_dct, ff_clip)

    total_ff = sum(len(ff_fake[m]["stems"]) for m in FF_METHODS) + len(ff_real["stems"])
    print(f"  FF++ total: {total_ff} (train for Exp 3, test for Exp 1)")

    # ── Run experiments ───────────────────────────────────────────────────────
    run_exp1(celeb_fake, celeb_real, ff_fake, ff_real)
    run_exp3(celeb_fake, celeb_real, ff_fake, ff_real)
    run_exp6(celeb_fake, celeb_real)

    elapsed = (time.time() - t_total) / 60
    print(f"\nAll experiments done in {elapsed:.1f} min")

if __name__ == "__main__":
    main()

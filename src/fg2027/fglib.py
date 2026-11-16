"""
fglib.py — shared code for the FG 2027 experiment pipeline.

Everything here is COPIED from the original scripts (not imported) so the
originals stay untouched and the pipeline cannot change their behaviour:
  ConcatLip, FusionB, CLIPOnly       run_rppg_dct_identity_split.py / run_clip_identity_split.py /
                                     run_final_experiments.py
  train_with_early_stop, video_auc   run_clip_identity_split.py / run_final_experiments.py
  train_fixed                        run_lomo_benchmark.py / run_clip_celebdf_protocols.py
  train_stage (val-loss selection)   run_clip_fusion.py
Changes vs. originals (logged in decisions.md):
  * torch.manual_seed / np.random.seed / random.seed(seed) immediately before model creation
  * deterministic algorithms (CUBLAS_WORKSPACE_CONFIG=:4096:8)
  * per-epoch validation curves are recorded (selection logic unchanged)
"""

import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); import rppg_paths as RP   # release: paths from configs/paths.json
HOME      = Path.home()
DATA      = RP.DATA
SRC       = RP.SRC
FG        = RP.RESULTS
CACHE     = FG / "cache"
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLIP_DIM  = 768
DCT_COLS  = [f"dct_{i}" for i in range(64)]

SEEDS_5   = [42, 7, 123, 999, 2024]
SEEDS_10  = [42, 7, 123, 999, 2024, 314, 271, 100, 555, 888]
TEST_IDS  = {'id0', 'id4', 'id6', 'id11', 'id13', 'id16', 'id23', 'id27', 'id54'}
VAL_IDS   = {'id8', 'id12', 'id19', 'id22', 'id34', 'id42', 'id44', 'id52', 'id56'}

METHOD_ORDER = [
    ("FS", "BlendFace"), ("FS", "Celeb-DF-v2"), ("FS", "GHOST"), ("FS", "HifiFace"),
    ("FS", "InSwapper"), ("FS", "MobileFaceSwap"), ("FS", "SimSwap"), ("FS", "UniFace"),
    ("FR", "DaGAN"), ("FR", "FSRT"), ("FR", "HyperReenact"), ("FR", "LIA"),
    ("FR", "LivePortrait"), ("FR", "MCNET"), ("FR", "TPSMM"),
    ("TF", "AniTalker"), ("TF", "EchoMimic"), ("TF", "EDTalk"), ("TF", "FLOAT"),
    ("TF", "IP_LAP"), ("TF", "Real3DPortrait"), ("TF", "SadTalker"),
]
ALL_METHODS = [m for _, m in METHOD_ORDER]
CAT_OF      = {m: c for c, m in METHOD_ORDER}
CAT_DIR     = {"FS": "FaceSwap", "FR": "FaceReenact", "TF": "TalkingFace"}
GF_METHODS  = [m for m in ALL_METHODS if m != "Celeb-DF-v2"]
FF_METHODS  = ["Deepfakes", "Face2Face", "FaceSwap", "FaceShifter", "NeuralTextures"]

# scripts whose logic this pipeline copies (their md5 goes into every provenance JSON)
ORIGINAL_SCRIPTS = ["run_rppg_dct_identity_split.py", "run_clip_identity_split.py",
                    "run_final_experiments.py", "run_clip_fusion.py",
                    "run_clip_celebdf_protocols.py", "run_lomo_benchmark.py"]


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def script_hashes():
    h = {f"fg2027/{p.name}": md5(p) for p in sorted((SRC / "fg2027").glob("*.py"))}
    h.update({s: md5(SRC / s) for s in ORIGINAL_SCRIPTS})
    return h


def set_determinism(fallback=False):
    """Deterministic algorithms; fallback = cudnn-only determinism (logged by caller)."""
    if fallback:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        return "fallback_cudnn_deterministic"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    return "use_deterministic_algorithms"


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


# ── Models ────────────────────────────────────────────────────────────────────

class ConcatLip(nn.Module):
    """rPPG+DCT concat (run_rppg_dct_identity_split.ConcatLip == run_lomo_benchmark.FusionMLP)."""
    def __init__(self, dropout=0.3):
        super().__init__()
        self.rppg_enc   = nn.Sequential(nn.Linear(160, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout))
        self.dct_enc    = nn.Sequential(nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, w, d, c=None):
        return self.classifier(torch.cat([self.rppg_enc(w), self.dct_enc(d)], dim=-1)).squeeze(-1)


class FusionBSub(nn.Module):
    """Fusion-B with an arbitrary subset of branches. With all three branches it is
    parameter-for-parameter identical to the original FusionB (same module creation order:
    clip_enc, rppg_enc, dct_enc, weight_logits, classifier)."""
    def __init__(self, branches=("clip", "rppg", "dct"), dropout=0.3):
        super().__init__()
        self.branches = tuple(b for b in ("clip", "rppg", "dct") if b in branches)
        if "clip" in self.branches:
            self.clip_enc = nn.Sequential(nn.Linear(CLIP_DIM, 256), nn.ReLU(), nn.Dropout(dropout))
        if "rppg" in self.branches:
            self.rppg_enc = nn.Sequential(nn.Linear(160, 256), nn.ReLU(), nn.Dropout(dropout))
        if "dct" in self.branches:
            self.dct_enc = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Dropout(dropout))
        k = len(self.branches)
        self.weight_logits = nn.Linear(k, k)
        self.classifier = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def get_weights(self):
        with torch.no_grad():
            dummy = torch.ones(1, len(self.branches), device=next(self.parameters()).device)
            w = F.softmax(self.weight_logits(dummy), dim=-1).squeeze(0).cpu().numpy()
        return dict(zip(self.branches, [float(x) for x in w]))

    def forward(self, w, d, c):
        hs = []
        if "clip" in self.branches: hs.append(F.normalize(self.clip_enc(c), dim=-1))
        if "rppg" in self.branches: hs.append(F.normalize(self.rppg_enc(w), dim=-1))
        if "dct" in self.branches:  hs.append(F.normalize(self.dct_enc(d), dim=-1))
        b = w.size(0)
        wts = F.softmax(self.weight_logits(torch.ones(b, len(hs), device=w.device)), dim=-1)
        h = sum(wts[:, i:i + 1] * hs[i] for i in range(len(hs)))
        return self.classifier(h).squeeze(-1)


class CLIPOnlyMLP(nn.Module):
    """The saved plain CLIP-only MLP (run_final_experiments.CLIPOnly)."""
    def __init__(self, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(CLIP_DIM, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 1))

    def forward(self, w, d, c):
        return self.net(c).squeeze(-1)


MODELS = {
    "rppg_dct":      lambda: ConcatLip(),
    "clip_only":     lambda: FusionBSub(("clip",)),
    "clip_only_mlp": lambda: CLIPOnlyMLP(),
    "clip_rppg":     lambda: FusionBSub(("clip", "rppg")),
    "clip_dct":      lambda: FusionBSub(("clip", "dct")),
    "clip_rppg_dct": lambda: FusionBSub(("clip", "rppg", "dct")),
}


# ── Data cache ────────────────────────────────────────────────────────────────

def load_cache(name):
    """name in {'celeb','ff'} → (meta DataFrame, W, D_raw, C)."""
    z = np.load(CACHE / f"{name}.npz")
    meta = pd.read_csv(CACHE / f"{name}_meta.csv", keep_default_na=False)
    return meta, z["W"], z["D"], z["C"]


def loose_split(meta):
    """Original first-identity rule (split_of): idA for fakes, identity for Celeb-real,
    YouTube-real (no identity) -> train."""
    first = meta["ids"].str.split("|").str[0]
    sp = np.where(first.isin(TEST_IDS), "test", np.where(first.isin(VAL_IDS), "val", "train"))
    sp = np.where(first == "", "train", sp)
    return pd.Series(sp, index=meta.index)


def csv_split(meta, protocol):
    """strict / appearance split from data/dataset_split_iddisj22_{protocol}.csv.
    Fakes absent from the CSV are excluded (split=None); reals as in the loose rule."""
    path = DATA / f"dataset_split_iddisj22_{protocol}.csv"
    df = pd.read_csv(path)
    fk = dict(zip(df.loc[df["class"] == "fake", "video_id"], df.loc[df["class"] == "fake", "split"]))
    sp = loose_split(meta).copy()
    is_fake = meta["kind"] == "fake"
    sp[is_fake] = meta.loc[is_fake, "stem"].map(fk)
    return sp.where(sp.notna(), None), path


def random_split(meta, split_seed=2027, fracs=(0.70, 0.15, 0.15)):
    """Random 70/15/15 split at video level (a real video's windows stay together)."""
    vids = sorted(meta["stem"].unique())
    rng = np.random.RandomState(split_seed)
    perm = rng.permutation(len(vids))
    n_tr = int(round(fracs[0] * len(vids))); n_va = int(round(fracs[1] * len(vids)))
    lab = {}
    for i, j in enumerate(perm):
        lab[vids[j]] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
    return meta["stem"].map(lab)


def assemble(idx, W, D, C, meta, scaler=None):
    """Arrays for a row-index set; fits the DCT scaler when none is given."""
    idx = np.asarray(idx, dtype=int)
    d = D[idx]
    if scaler is None:
        scaler = StandardScaler()
        ds = scaler.fit_transform(d).astype(np.float32) if len(d) else d
    else:
        ds = scaler.transform(d).astype(np.float32) if len(d) else d
    labels = (meta["kind"].values[idx] == "fake").astype(np.float32)
    stems = meta["stem"].values[idx].tolist()
    return dict(W=W[idx], D=ds, C=C[idx], L=labels, S=stems), scaler


# ── Training / evaluation ─────────────────────────────────────────────────────

def predict(model, a):
    model.eval()
    W = torch.from_numpy(a["W"]).to(DEVICE); D = torch.from_numpy(a["D"]).to(DEVICE)
    C = torch.from_numpy(a["C"]).to(DEVICE)
    out = []
    with torch.no_grad():
        for i in range(0, len(W), 256):
            out.append(model(W[i:i + 256], D[i:i + 256], C[i:i + 256]))
    return torch.cat(out) if out else torch.zeros(0, device=DEVICE)


def video_auc_from_logits(logits, a):
    probs = torch.sigmoid(logits).cpu().numpy()
    df = pd.DataFrame({"stem": a["S"], "prob": probs, "label": a["L"]})
    dv = df.groupby("stem").agg({"prob": "mean", "label": "first"}).reset_index()
    if dv["label"].nunique() < 2:
        return float("nan")
    return float(roc_auc_score(dv["label"], dv["prob"]))


def video_auc(model, a):
    return video_auc_from_logits(predict(model, a), a)


def _loader(a, seed):
    return DataLoader(TensorDataset(torch.from_numpy(a["W"]), torch.from_numpy(a["D"]),
                                    torch.from_numpy(a["C"]), torch.from_numpy(a["L"])),
                      batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))


def _crit(tr):
    n_fake = int(tr["L"].sum()); n_real = int((tr["L"] == 0).sum())
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_real / max(n_fake, 1)], device=DEVICE))


def _epoch(model, loader, crit, opt):
    model.train()
    for wb, db, cb, lb in loader:
        wb, db, cb, lb = wb.to(DEVICE), db.to(DEVICE), cb.to(DEVICE), lb.to(DEVICE)
        opt.zero_grad()
        crit(model(wb, db, cb), lb).backward()
        opt.step()


def train_early_stop(model, tr, va, seed, n_epochs=30, lr=1e-3, patience=5, val_score=None):
    """run_clip_identity_split.train_with_early_stop. val_score(model) -> float overrides the
    pooled video-level val AUC (used for category-balanced selection)."""
    torch.manual_seed(seed); np.random.seed(seed)
    crit = _crit(tr)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    loader = _loader(tr, seed)
    best_auc, best_state, best_ep, no_improve, curve = -1.0, None, None, 0, []
    for ep in range(n_epochs):
        _epoch(model, loader, crit, opt)
        v = val_score(model) if val_score else video_auc(model, va)
        curve.append(dict(epoch=ep + 1, **(v if isinstance(v, dict) else {"val_auc": v})))
        v = v["val_auc"] if isinstance(v, dict) else v
        if np.isnan(v) or v > best_auc:
            best_auc = v if not np.isnan(v) else best_auc
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
            best_ep = ep + 1
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, dict(curve=curve, selected_epoch=best_ep, best_val=best_auc,
                       selection="best val AUC, patience 5", epochs_run=len(curve))


def train_fixed(model, tr, seed, n_epochs=30, lr=1e-3):
    """run_lomo_benchmark.train_model / run_clip_celebdf_protocols.train_model (no validation)."""
    torch.manual_seed(seed); np.random.seed(seed)
    crit = _crit(tr)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    loader = _loader(tr, seed)
    for _ in range(n_epochs):
        _epoch(model, loader, crit, opt)
    return model, dict(curve=None, selected_epoch=n_epochs, selection="fixed epochs, no validation",
                       epochs_run=n_epochs)


def train_stage_valloss(model, tr, va, seed, lr, n_epochs):
    """run_clip_fusion.train_stage: fixed epochs, keep the state with lowest val loss.
    Val AUC is recorded per epoch for provenance only."""
    torch.manual_seed(seed); np.random.seed(seed)
    crit = _crit(tr)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    loader = _loader(tr, seed)
    vL = torch.from_numpy(va["L"]).to(DEVICE)
    best_loss, best_state, best_ep, curve = float("inf"), None, None, []
    for ep in range(n_epochs):
        _epoch(model, loader, crit, opt)
        logits = predict(model, va)
        loss = crit(logits, vL).item()
        curve.append(dict(epoch=ep + 1, val_loss=loss, val_auc=video_auc_from_logits(logits, va)))
        if loss < best_loss:
            best_loss, best_ep = loss, ep + 1
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, dict(curve=curve, selected_epoch=best_ep, best_val_loss=best_loss,
                       selection="lowest val loss over all epochs", epochs_run=n_epochs)


def class_counts(a):
    return dict(fake=int(a["L"].sum()), real_windows=int((a["L"] == 0).sum()),
                real_videos=len({s for s, l in zip(a["S"], a["L"]) if l == 0}))


def write_json_atomic(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    os.replace(tmp, path)


def write_csv_atomic(path, df):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)

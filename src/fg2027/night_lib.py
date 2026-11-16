"""
night_lib.py — shared helpers for the overnight H / I / J stages.

Training code is an exact copy of c_train.py (ResNet: fixed 30 epochs) and fglib (early stopping), so models retrained
here with the same seed are bit-identical to the earlier runs (deterministic mode); J1 verifies this.
Outputs follow the standard schema used everywhere in fg2027:
  C/raw/<exp>/<protocol>/<model>/s<seed>.{csv,counts.csv,preds.csv,json}
"""

import json
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve

import c_lib as C
import c_train as T
import fglib as L

FG = L.FG
MODELS_DIR = FG / "models"


# ── raw window loading (no z-score) ───────────────────────────────────────────

def load_raw(set_name, signal):
    """c_train.load_windows with the final per-window z-score disabled → raw traces (same rows, same order)."""
    orig = T.zscore
    try:
        T.zscore = lambda x: x
        return T.load_windows(set_name, signal)
    finally:
        T.zscore = orig


def zs(x):
    return T.zscore(x)


def fs_of(set_name, fps):
    if set_name in ("fps30", "res_norm"): return 30.0
    if set_name in ("fps25", "res25") or set_name.startswith("fps25_crf"): return 25.0
    return float(fps)


# ── models ────────────────────────────────────────────────────────────────────

def train_resnet(X, y, seed, epochs=30):
    """Exact copy of the c_train.py ResNet branch (seed_all → model → manual_seed → generator → fixed epochs)."""
    L.seed_all(seed)
    model = T.Waveform1DResNet(dropout=0.5).to(L.DEVICE)
    Xt = torch.from_numpy(X).to(L.DEVICE); yt = torch.from_numpy(y).to(L.DEVICE)
    pw = torch.tensor([(y == 0).sum() / max(y.sum(), 1)], device=L.DEVICE)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    torch.manual_seed(seed); np.random.seed(seed)
    g = torch.Generator(device=L.DEVICE); g.manual_seed(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), device=L.DEVICE, generator=g)
        for s in range(0, len(Xt), 64):
            ix = perm[s:s + 64]
            opt.zero_grad(); crit(model(Xt[ix]).reshape(-1), yt[ix]).backward(); opt.step()
    model.eval()
    return model


def predict_resnet(model, X):
    with torch.no_grad():
        Xe = torch.from_numpy(np.asarray(X, np.float32))
        return np.concatenate([torch.sigmoid(model(Xe[s:s + 512].to(L.DEVICE)).reshape(-1)).cpu().numpy()
                               for s in range(0, len(Xe), 512)]) if len(Xe) else np.zeros(0, np.float32)


class DctMLP(nn.Module):
    """Paper 2 DCT-only MLP (run_rppg_dct_only_id_split.py): Linear(in→64)→BN→ReLU→Dropout(0.3)→Linear(64→1)."""
    def __init__(self, in_dim=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, w, d, c=None):
        return self.net(d).squeeze(-1)


def train_mlp(D_tr, y_tr, s_tr, D_va, y_va, s_va, seed, epochs=30):
    """Paper 2 DCT-only protocol: AdamW 1e-3 / 5e-4, batch 64, weighted BCE, early stopping (patience 5) on val video AUC
    (fglib.train_early_stop). Features are already standardised by the caller (scaler fit on train)."""
    L.seed_all(seed)
    model = DctMLP(D_tr.shape[1]).to(L.DEVICE)
    mk = lambda D_, y_, s_: dict(W=np.zeros((len(D_), 1), np.float32), D=D_.astype(np.float32), C=np.zeros((len(D_), 1), np.float32),
                                 L=y_.astype(np.float32), S=list(s_))
    model, info = L.train_early_stop(model, mk(D_tr, y_tr, s_tr), mk(D_va, y_va, s_va), seed, n_epochs=epochs)
    return model, info, mk


def predict_mlp(model, D):
    a = dict(W=np.zeros((len(D), 1), np.float32), D=np.asarray(D, np.float32), C=np.zeros((len(D), 1), np.float32),
             L=np.zeros(len(D), np.float32), S=[""] * len(D))
    return torch.sigmoid(L.predict(model, a)).cpu().numpy() if len(D) else np.zeros(0, np.float32)


def save_model(model, name):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    p = MODELS_DIR / f"{name}.pt"
    tmp = p.with_name(p.name + ".tmp"); torch.save(model.state_dict(), tmp); tmp.replace(p)
    return p


# ── evaluation / outputs ──────────────────────────────────────────────────────

def video_table(keys, kinds, methods, probs):
    df = pd.DataFrame(dict(key=keys, kind=kinds, method=methods, prob=probs))
    v = df.groupby(["key", "kind", "method"], as_index=False).prob.mean()
    v["label"] = (v.kind == "fake").astype(int)
    return v


def per_method_auc(v, order=None):
    reals = v[v.kind == "real"]
    out = {}
    ms = sorted(set(v.loc[v.kind == "fake", "method"]), key=lambda m: (order.index(m) if order and m in order else 99, m))
    for m in ms:
        t = pd.concat([v[v.method == m], reals])
        out[m] = float(roc_auc_score(t.label, t.prob)) if t.label.nunique() == 2 else float("nan")
    return out


def eer_threshold(labels, probs):
    fpr, tpr, thr = roc_curve(labels, probs)
    i = np.argmin(np.abs((1 - tpr) - fpr))
    return float(thr[i])


def write_run(exp, protocol, model_name, seed, v, extra=None, category=None, dry=False):
    """Standard outputs from a video-level table v (key, kind, method, prob, label)."""
    aucs = per_method_auc(v, L.ALL_METHODS)
    base = C.CX / ("raw_dry" if dry else "raw") / exp / protocol / model_name / f"s{seed}"
    L.write_csv_atomic(str(base) + ".preds.csv", v[["key", "kind", "method", "prob", "label"]])
    reals = int((v.kind == "real").sum())
    L.write_csv_atomic(str(base) + ".counts.csv", pd.DataFrame(
        [dict(experiment=exp, protocol=protocol, model=model_name, method=m, seed=seed,
              n_test_fake=int((v.method == m).sum()), n_test_real_videos=reals) for m in aucs]))
    prov = dict(experiment=exp, protocol=protocol, model=model_name, seed=seed, test_auc_per_method=aucs,
                test_auc_overall=float(np.nanmean(list(aucs.values()))) if aucs else None, scripts_md5=L.script_hashes(),
                timestamp_utc=datetime.now(timezone.utc).isoformat(), host=socket.gethostname(), dry_run=dry, **(extra or {}))
    L.write_json_atomic(str(base) + ".json", prov)
    cat = lambda m: category or L.CAT_OF.get(m, "FF" if m in ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter") else "other")
    L.write_csv_atomic(str(base) + ".csv", pd.DataFrame([dict(experiment=exp, protocol=protocol, model=model_name, method=m,
                                                             category=cat(m), seed=seed, auc=a) for m, a in aucs.items()]))
    return aucs


def run_done(exp, protocol, model_name, seed, dry=False):
    return (C.CX / ("raw_dry" if dry else "raw") / exp / protocol / model_name / f"s{seed}.csv").exists()


# ── spectral helpers ──────────────────────────────────────────────────────────

def band_mask(n, fs, lo, hi):
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    return (f >= lo) & (f < hi) & (f > 0)


def band_fraction(x, fs, lo, hi):
    X = np.abs(np.fft.rfft(x - x.mean())) ** 2
    X[0] = 0
    return float(X[band_mask(len(x), fs, lo, hi)].sum() / max(X.sum(), 1e-20))


def lowpass(x, fs, fc):
    """Zero-phase low-pass: zero rFFT bins at f >= fc (mean kept)."""
    f = np.fft.rfftfreq(len(x), d=1.0 / fs)
    X = np.fft.rfft(x - x.mean()); X[f >= fc] = 0
    return (np.fft.irfft(X, n=len(x)) + x.mean()).astype(np.float32)


def add_band_noise(x, fs, lo, hi, target_frac, rng):
    """Add zero-mean noise confined to [lo, hi) Hz so the window's [lo, hi) power fraction reaches target_frac
    (no change if already ≥ target). Noise power solves (P_band + P_n) / (P_tot + P_n) = target."""
    n = len(x)
    X = np.abs(np.fft.rfft(x - x.mean())) ** 2; X[0] = 0
    m = band_mask(n, fs, lo, hi)
    p_band, p_tot = X[m].sum(), X.sum()
    if p_tot <= 0 or p_band / p_tot >= target_frac or target_frac >= 1:
        return x.astype(np.float32)
    p_need = (target_frac * p_tot - p_band) / (1 - target_frac)
    Z = np.zeros(n // 2 + 1, complex)
    Z[m] = rng.normal(size=m.sum()) + 1j * rng.normal(size=m.sum())
    z = np.fft.irfft(Z, n=n)
    Zp = np.abs(np.fft.rfft(z)) ** 2
    z *= np.sqrt(p_need / max(Zp.sum(), 1e-20))
    return (x + z).astype(np.float32)

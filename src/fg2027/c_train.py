#!/usr/bin/env python3
"""
c_train.py — one training run for C1–C4 (talking-face subset, identity-disjoint split).

Split: 41/9/9 identity partition (TF filenames carry one celebrity ID, so loose == strict);
       reals = Celeb-real (the TF source class), YouTube-real excluded.
C1–C3 classifier: PulseGuard 1D ResNet (copied from run_control_green_chrom.py: dropout 0.5,
       AdamW lr 1e-3 wd 5e-4, batch 64, FIXED 30 epochs, no validation, pos_weight = n_real/n_fake,
       per-window z-score).
C4 classifier: clip_only = Fusion-B with only the CLIP branch (fglib), identity-split procedure
       (early stopping on pooled val video AUC, patience 5).
Evaluation (current protocol): test identities only; video-level AUC (mean prob over a video's
       windows) per method = that method's test fakes vs all test reals; overall = mean of the 7.
       The August-style pooled window-level AUC is stored in the provenance JSON.

spec JSON: {"experiment": "C1|C2|C3a|C3b|C4", "set": "full_native|native|fps30|reenc_native_fps",
            "signal": "rppg|green|chrom|rppg_shuf|green_shuf|chrom_shuf|bg_green|bg_chrom|clip", "seed": int}
Outputs: results/fg2027/C/raw/<experiment>/<protocol>/<model>/s<seed>.{csv,counts.csv,preds.csv,json}
"""

import argparse
import json
import socket
import sys
import time
import traceback
from datetime import datetime, timezone

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

import c_lib as C
import fglib as L

WAVE = C.DATA / "waveforms" / "CelebDF"


# ── PulseGuard 1D ResNet (copied from run_control_green_chrom.py) ─────────────
class BasicBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.shortcut = (nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
                         if stride != 1 or in_ch != out_ch else nn.Identity())

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.drop(torch.relu(self.bn2(self.conv2(out))))
        return torch.relu(out + self.shortcut(x))


class Waveform1DResNet(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        c1, c2, c3 = 32, 64, 128
        self.stem = nn.Sequential(nn.Conv1d(1, c1, 7, padding=3, bias=False), nn.BatchNorm1d(c1),
                                  nn.ReLU(inplace=True), nn.MaxPool1d(2))
        self.stage1 = nn.Sequential(BasicBlock1D(c1, c1, dropout=dropout), BasicBlock1D(c1, c1, dropout=dropout))
        self.stage2 = nn.Sequential(BasicBlock1D(c1, c2, stride=2, dropout=dropout), BasicBlock1D(c2, c2, dropout=dropout))
        self.stage3 = nn.Sequential(BasicBlock1D(c2, c3, stride=2, dropout=dropout), BasicBlock1D(c3, c3, dropout=dropout))
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(c3, 1)

    def forward(self, x):
        if x.dim() == 2: x = x.unsqueeze(1)
        return self.fc(self.gap(self.stage3(self.stage2(self.stage1(self.stem(x))))).squeeze(-1)).squeeze(-1)


def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-6)


def split_of(identity):
    return "test" if identity in L.TEST_IDS else "val" if identity in L.VAL_IDS else "train"


KF_FREQS = [2.5 * k for k in range(1, 7)]            # D3: keyframe rate (30 fps / 12) and harmonics
CTL_FREQS = [1.25 + 2.5 * k for k in range(0, 6)]    # D3 control: same comb shifted half a period


def notch(x, fs, kind):
    """D3: zero-phase notch by zeroing rFFT bins within ±0.15 Hz of each target below Nyquist."""
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    X = np.fft.rfft(x - x.mean())
    for f0 in (KF_FREQS if kind == "notchkf" else CTL_FREQS):
        if f0 + 0.15 < fs / 2:
            X[np.abs(freqs - f0) <= 0.15] = 0
    return (np.fft.irfft(X, n=len(x)) + x.mean()).astype(np.float32)


STORED_SETS = ("full_native", "f_native", "g_native")
FF_WAVE = C.DATA / "waveforms" / "FaceForensics++"
_GMAP = None


def g_map():
    """G: key -> (method, stem, official split) from results/fg2027/G/g_sample.csv."""
    global _GMAP
    if _GMAP is None:
        g = pd.read_csv(L.FG / "G" / "g_sample.csv", dtype={"stem": str})
        _GMAP = {r.key: (r.method, r.stem, r.split) for r in g.itertuples()}
    return _GMAP


def stored_rf(method, kind, stem, k, set_name=None):
    if set_name == "g_native":                       # stored FF++ RhythmFormer waveforms (extract_waveforms_ff.py)
        return FF_WAVE / "original" / f"original__{stem}_w{k}.npy" if kind == "real" else FF_WAVE / method / f"{method}__{stem}.npy"
    if kind == "real":
        return WAVE / "Celeb-real" / f"{stem}_w{k}.npy"
    return WAVE / L.CAT_DIR[L.CAT_OF[method]] / method / f"{stem}.npy"


BANDS = {"bandlow": (0.0, 0.7), "bandcard": (0.7, 4.0), "bandhigh": (4.0, 1e9),   # D6
         "bandhigh12": (4.0, 12.0)}                                                  # D7: capped below the 12.5 Hz Nyquist


def band(x, fs, which):
    """D6: zero-phase band filter by keeping only rFFT bins with lo <= f < hi (DC removed, mean restored)."""
    lo, hi = BANDS[which]
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    X = np.fft.rfft(x - x.mean())
    X[~((freqs >= lo) & (freqs < hi)) | (freqs == 0)] = 0
    return (np.fft.irfft(X, n=len(x)) + x.mean()).astype(np.float32)


def load_windows(set_name, signal):
    """Per-window rows: key, kind, method, split, k, x (160,)."""
    d = C.CX / "extract" / set_name
    rows = []
    for p in sorted(d.glob("*.npz")):
        z = np.load(p, allow_pickle=False)
        if str(z["status"]) != "ok" or len(z["windows"]) == 0:
            continue
        key, kind = str(z["key"]), str(z["kind"])
        if set_name == "g_native":
            if key not in g_map(): continue
            method, stem, gsplit = g_map()[key]
        else:
            method = key.split("__")[0] if kind == "fake" else "Celeb-real"
            stem = key.split("__")[1] if kind == "fake" else key
        ident = stem.split("_")[0]
        for i, k in enumerate(z["windows"].tolist()):
            if set_name in STORED_SETS:
                # stored RhythmFormer waveforms; identical window set for every signal of the run
                f = stored_rf(method, kind, stem, k, set_name)
                if not f.exists():
                    continue
                if "_band" in signal:                             # G3: band split on stored-RF sets
                    base, which = signal.rsplit("_", 1)
                    raw = np.load(f).astype(np.float32) if base == "rppg" else z[base][i].astype(np.float32)
                    x = band(raw, float(z["fps"]), which)
                elif signal == "rppg":
                    x = np.load(f).astype(np.float32)
                elif signal == "rppg_shuf":                       # RhythmFormer rerun on frame-shuffled crops
                    x = z["rppg_shuf"][i].astype(np.float32)
                else:
                    x = z[signal.replace("_shuf", "")][i].astype(np.float32)
                    if signal.endswith("_shuf"): x = x[C.shuffle_perm(key, k)]
            elif "_band" in signal:
                base, which = signal.rsplit("_", 1)
                fs = 30.0 if set_name in ("fps30", "res_norm") else 25.0 if (set_name in ("fps25", "res25") or set_name.startswith("fps25_crf")) else float(z["fps"])
                x = band(z[base][i].astype(np.float32), fs, which)
            elif "_notch" in signal:
                base, kind_ = signal.rsplit("_", 1)
                fs = 30.0 if set_name in ("fps30", "res_norm") else 25.0 if (set_name in ("fps25", "res25") or set_name.startswith("fps25_crf")) else float(z["fps"])
                x = notch(z[base][i].astype(np.float32), fs, kind_)
            elif signal.endswith("_shuf") and signal != "rppg_shuf":
                x = z[signal.replace("_shuf", "")][i].astype(np.float32)[C.shuffle_perm(key, k)]
            else:
                x = z[signal][i].astype(np.float32)
            rows.append((key, kind, method, gsplit if set_name == "g_native" else split_of(ident), k, zscore(x)))
    return rows


def load_clip(set_name):
    s = pd.read_csv(C.CX / "c2b_sample.csv")
    rows = []
    for r in s.itertuples():
        f = C.CX / "clip" / set_name / f"{r.key}.npy"
        if f.exists():
            rows.append((r.key, r.kind, r.method, split_of(r.identity), 0, np.load(f).astype(np.float32)))
    return rows


def video_aucs(keys, kinds, methods, probs):
    df = pd.DataFrame(dict(key=keys, kind=kinds, method=methods, prob=probs))
    v = df.groupby(["key", "kind", "method"], as_index=False).prob.mean()
    v["label"] = (v.kind == "fake").astype(int)
    reals = v[v.kind == "real"]
    aucs, counts = {}, {}
    for m in sorted(set(v.loc[v.kind == "fake", "method"]), key=lambda x: L.ALL_METHODS.index(x) if x in L.ALL_METHODS else 100 + sorted(set(v.method)).index(x)):
        f = v[v.method == m]
        t = pd.concat([f, reals])
        aucs[m] = float(roc_auc_score(t.label, t.prob)) if len(f) and len(reals) else float("nan")
        counts[m] = dict(n_test_fake=len(f), n_test_real_videos=len(reals),
                         n_test_real_windows=int((df.kind == "real").sum()))
    return aucs, counts, v


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--spec", required=True); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    spec = json.loads(a.spec)
    torch.set_num_threads(2)
    det = L.set_determinism()
    t0 = time.time()
    exp, set_name, signal, seed = spec["experiment"], spec["set"], spec["signal"], spec["seed"]
    protocol = ("ff_official_native" if set_name == "g_native" else
                f"iddisj_strict_native_{spec['category']}" if set_name == "f_native"
                else "tf_iddisj_" + ("native_full" if set_name == "full_native" else set_name))
    model_name = "clip_only" if signal == "clip" else f"resnet1d_{signal}"
    rows = load_clip(set_name) if signal == "clip" else load_windows(set_name, signal)
    if spec.get("category"):                 # F3: one model per category (FS or FR) + all reals
        rows = [r for r in rows if r[1] == "real" or L.CAT_OF.get(r[2]) == spec["category"]]
    keys = np.array([r[0] for r in rows]); kinds = np.array([r[1] for r in rows])
    methods = np.array([r[2] for r in rows]); splits = np.array([r[3] for r in rows])
    X = np.stack([r[5] for r in rows]).astype(np.float32)
    y = (kinds == "fake").astype(np.float32)
    tr, va, te = splits == "train", splits == "val", splits == "test"
    epochs = 1 if a.dry else 30
    L.seed_all(seed)
    tinfo = {}
    if signal == "clip":
        z160, z64 = np.zeros((len(X), 160), np.float32), np.zeros((len(X), 64), np.float32)
        mk = lambda m: dict(W=z160[m], D=z64[m], C=X[m], L=y[m], S=keys[m].tolist())
        model = L.MODELS["clip_only"]().to(L.DEVICE)
        model, tinfo = L.train_early_stop(model, mk(tr), mk(va), seed, n_epochs=epochs)
        logits = L.predict(model, mk(te))
        probs = torch.sigmoid(logits).cpu().numpy()
        hp = dict(model="Fusion-B CLIP branch", optimizer="AdamW", lr=1e-3, weight_decay=5e-4, batch_size=64,
                  max_epochs=epochs, early_stopping="pooled val video AUC, patience 5", dropout=0.3)
    else:
        model = Waveform1DResNet(dropout=0.5).to(L.DEVICE)
        Xt = torch.from_numpy(X[tr]).to(L.DEVICE); yt = torch.from_numpy(y[tr]).to(L.DEVICE)
        pw = torch.tensor([(y[tr] == 0).sum() / max(y[tr].sum(), 1)], device=L.DEVICE)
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
        with torch.no_grad():
            Xe = torch.from_numpy(X[te])
            probs = np.concatenate([torch.sigmoid(model(Xe[s:s + 512].to(L.DEVICE)).reshape(-1)).cpu().numpy()
                                    for s in range(0, len(Xe), 512)])
        tinfo = dict(curve=None, selected_epoch=epochs, selection="fixed 30 epochs, no validation (PulseGuard)")
        hp = dict(model="PulseGuard Waveform1DResNet (240,161 params)", optimizer="AdamW", lr=1e-3, weight_decay=5e-4,
                  batch_size=64, epochs=epochs, dropout=0.5, pos_weight="n_real/n_fake (train windows)",
                  input="per-window z-score")
    aucs, counts, vid = video_aucs(keys[te].tolist(), kinds[te].tolist(), methods[te].tolist(), probs)
    pooled = float(roc_auc_score(y[te], probs))
    base = C.CX / ("raw_dry" if a.dry else "raw") / exp / protocol / model_name / f"s{seed}"
    L.write_csv_atomic(str(base) + ".preds.csv", vid)
    L.write_csv_atomic(str(base) + ".counts.csv", pd.DataFrame(
        [dict(experiment=exp, protocol=protocol, model=model_name, method=m, seed=seed, **c) for m, c in counts.items()]))
    cnt = lambda m: dict(fake=int(y[m].sum()), real_windows=int((y[m] == 0).sum()),
                         real_videos=int(len(set(keys[m & (y == 0)]))), fake_videos=int(len(set(keys[m & (y == 1)]))))
    prov = dict(experiment=exp, protocol=protocol, model=model_name, method="all 7 TF methods", seed=seed,
                signal=signal, video_set=set_name,
                split_rule="41/9/9 identity split (TEST/VAL IDs as Paper 1); TF has one celebrity ID per file so loose == strict; reals = Celeb-real",
                sample_csv=(None if set_name == "full_native" else "results/fg2027/F/f_sample.csv" if set_name == "f_native"
                            else "results/fg2027/G/g_sample.csv" if set_name == "g_native"
                            else "results/fg2027/C/c2b_sample.csv"),
                sample_csv_md5=(None if set_name == "full_native" else L.md5(L.FG / "F" / "f_sample.csv") if set_name == "f_native"
                                else L.md5(L.FG / "G" / "g_sample.csv") if set_name == "g_native"
                                else L.md5(C.CX / "c2b_sample.csv")),
                scripts_md5=L.script_hashes(), hyperparameters=dict(**hp, determinism=det, torch_threads=2),
                sample_counts=dict(train=cnt(tr), val=cnt(va), test=cnt(te)),
                val_curve=tinfo.get("curve"), selected_epoch=tinfo.get("selected_epoch"), selection=tinfo.get("selection"),
                test_auc_per_method=aucs, test_auc_overall=float(np.nanmean(list(aucs.values()))),
                test_auc_pooled_window_level=pooled, dry_run=a.dry, wall_time_s=round(time.time() - t0, 1),
                timestamp_utc=datetime.now(timezone.utc).isoformat(), host=socket.gethostname(),
                gpu=torch.cuda.get_device_name(0))
    L.write_json_atomic(str(base) + ".json", prov)
    L.write_csv_atomic(str(base) + ".csv", pd.DataFrame(
        [dict(experiment=exp, protocol=protocol, model=model_name, method=m, category=L.CAT_OF.get(m, "FF" if set_name == "g_native" else "TF"), seed=seed, auc=v)
         for m, v in aucs.items()]))
    print(f"OK {spec} overall={prov['test_auc_overall']:.4f} pooled_window={pooled:.4f} {prov['wall_time_s']}s")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(); sys.exit(1)

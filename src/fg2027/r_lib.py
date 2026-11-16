"""
r_lib.py — traces and matched-sampling rows for the review stages (R1, R2, R6, R8).

Matched temporal sampling (R1): every video contributes exactly ONE window, frames 0..L-1 (L = 160 unless stated), for reals
and fakes alike; videos with fewer than L native frames are excluded (so no window is stretched). The video set is the same for
every signal: extraction ok (r_extract), at least L frames, and a RhythmFormer window-0 waveform available (C extraction /
stored Paper-1 waveforms) — so face/background/full-frame CHROM, green and RhythmFormer are compared on identical videos.
Traces from the per-frame means of r_extract:
  chrom / bg_chrom / ff_chrom   c_lib.chrom_signal (de Haan & Jeanne 2013), on face box / C3a background / whole frame
  green / ff_green              green-channel mean
  pos / bg_pos / ff_pos         POS (Wang et al. 2017): sliding window l = round(1.6 s · fs); C_n = C / mean(C) over the
                                sub-window; S = [[0, 1, −1], [−2, 1, 1]] · C_n; h = S1 + (σ(S1)/σ(S2)) · S2; overlap-added
                                after removing each h's mean
  rppg                          RhythmFormer waveform of window 0 (frames 0–159; C npz or stored waveform)
Conditions: plain, shuf (c_lib.shuffle_perm), bandlow / bandcard / bandhigh12 (c_train.band, fs = 25 for fps25, file fps else).
"""

import numpy as np
import pandas as pd

import c_lib as C
import c_train as T
import fglib as L

RD = L.FG / "R"
POS_P = np.array([[0, 1, -1], [-2, 1, 1]], np.float64)


def pos_signal(rgb, fs):
    rgb = np.asarray(rgb, np.float64); n = len(rgb); l = max(2, int(round(1.6 * fs)))
    H = np.zeros(n)
    for m in range(0, n - l + 1):
        c = rgb[m:m + l]; mu = c.mean(0)
        if np.any(mu <= 0): continue
        cn = (c / mu).T
        s = POS_P @ cn
        h = s[0] + (s[0].std() / (s[1].std() + 1e-12)) * s[1]
        H[m:m + l] += h - h.mean()
    return H.astype(np.float32)


def meta(set_name):
    """key -> (kind, method, stem, split, category)"""
    if set_name == "f_native":
        s = pd.read_csv(L.FG / "F" / "f_sample.csv")
        return {r.key: (r.kind, r.method, r.stem, r.split, r.category) for r in s.itertuples()}
    if set_name == "g_native":
        s = pd.read_csv(L.FG / "G" / "g_sample.csv", dtype={"stem": str})
        return {r.key: (r.kind, r.method, r.stem, r.split, "FF") for r in s.itertuples()}
    if set_name == "yt_native":
        return {p.stem: ("real", "YouTube-real", p.stem, "none", "real") for p in sorted((C.CELEB / "YouTube-real").glob("*.mp4"))}
    s = pd.read_csv(C.CX / "c2b_sample.csv")
    return {r.key: (r.kind, r.method if r.kind == "fake" else "Celeb-real", r.stem, r.split, "TF" if r.kind == "fake" else "real") for r in s.itertuples()}


_RF_CACHE = {}


def rf_window0(set_name, key, kind, method, stem):
    if set_name in ("f_native", "g_native"):
        f = T.stored_rf(method, kind, stem, 0, set_name)
        return np.load(f).astype(np.float32) if f.exists() else None
    if set_name == "yt_native":
        f = C.DATA / "waveforms" / "CelebDF" / "YouTube-real" / f"{key}_w0.npy"
        return np.load(f).astype(np.float32) if f.exists() else None
    p = C.CX / "extract" / set_name / f"{key}.npz"
    if not p.exists(): return None
    z = np.load(p)
    if str(z["status"]) != "ok": return None
    w = z["windows"].tolist()
    return z["rppg"][w.index(0)].astype(np.float32) if 0 in w and len(z["rppg"]) else None


def trace(z, signal, fs, Lw):
    if signal.endswith("_resid"):          # K1 residual: z(face) − z(background), re-z-scored by rows() like every input
        b = signal[:-6]
        return (T.zscore(trace(z, b, fs, Lw)) - T.zscore(trace(z, "bg_" + b, fs, Lw))).astype(np.float32)
    reg = {"chrom": "rgb_face", "green": "rgb_face", "pos": "rgb_face", "bg_chrom": "rgb_bg", "bg_green": "rgb_bg", "bg_pos": "rgb_bg",
           "ff_chrom": "rgb_ff", "ff_green": "rgb_ff", "ff_pos": "rgb_ff"}[signal]
    rgb = z[reg][:Lw]
    if signal.endswith("pos"): return pos_signal(rgb, fs)
    if signal.endswith("green"): return rgb[:, 1].astype(np.float32)
    return C.chrom_signal(rgb.astype(np.float32))


def rf6(set_name, key, Lw):
    """R6: RhythmFormer waveform of frames 0..Lw-1 (r6_rf.py), or None."""
    p = RD / "r6_rf" / set_name / f"{key}.npz"
    if not p.exists(): return None
    z = np.load(p); k = f"rppg_L{Lw}"
    return z[k].astype(np.float32) if k in z.files else None


def video_set(set_name, Lw=160, need_rf=True, need_rf6=False):
    """Matched set: extraction ok, >= Lw native frames, RF window 0 available (if need_rf), R6 RF at Lw available (if need_rf6)."""
    mt = meta(set_name); out = {}
    for p in sorted((RD / "extract" / set_name).glob("*.npz")):
        z = np.load(p)
        key = str(z["key"])
        if str(z["status"]) != "ok" or key not in mt or int(z["n_read"]) < Lw: continue
        kind, method, stem, split, cat = mt[key]
        if need_rf and rf_window0(set_name, key, kind, method, stem) is None: continue
        if need_rf6 and rf6(set_name, key, Lw) is None: continue
        out[key] = (p, kind, method, stem, split, cat)
    return out


def rows(set_spec, signal, cond, Lw=160, vs=None):
    s, cat = (set_spec.split(":") + [None])[:2]
    vs = vs if vs is not None else video_set(s, Lw)
    out = []
    for key, (p, kind, method, stem, split, c) in vs.items():
        if cat and kind == "fake" and c != cat: continue
        z = np.load(p); fs = 25.0 if s == "fps25" else float(z["fps"])
        x = (rf_window0(s, key, kind, method, stem) if signal == "rppg" else rf6(s, key, Lw) if signal == "rppg_r6"
             else trace(z, signal, fs, Lw))
        if x is None: continue
        if cond == "shuf":
            import zlib
            x = x[C.shuffle_perm(key, 0)] if len(x) == C.N_FRAMES else x[np.random.RandomState(zlib.crc32(f"{key}#L{len(x)}".encode()) & 0x7FFFFFFF).permutation(len(x))]
        elif cond.startswith("band"): x = T.band(x.astype(np.float32), fs, cond)
        elif cond in ("notchkf", "notchctl"): x = T.notch(np.asarray(x, np.float32), fs, cond)     # U6: D3 notches (c_train.notch)
        out.append((key, kind, method if kind == "fake" else ("real" if s != "g_native" else "FF++-real"), split, T.zscore(np.asarray(x, np.float32))))
    return out


def check(set_name, n=20):
    """CHROM / green of frames 0–159 from r_extract vs the stored C window-0 traces (same box, same frames)."""
    diffs = []
    for p in sorted((RD / "extract" / set_name).glob("*.npz"))[:n]:
        z = np.load(p); key = str(z["key"])
        cz = C.CX / "extract" / set_name / f"{key}.npz"
        if str(z["status"]) != "ok" or int(z["n_read"]) < 160 or not cz.exists(): continue
        c = np.load(cz)
        if str(c["status"]) != "ok" or 0 not in c["windows"].tolist(): continue
        i = c["windows"].tolist().index(0)
        diffs.append(dict(key=key, chrom=float(np.abs(trace(z, "chrom", 25, 160) - c["chrom"][i]).max()),
                          green=float(np.abs(trace(z, "green", 25, 160) - c["green"][i]).max()),
                          bg_chrom=float(np.abs(trace(z, "bg_chrom", 25, 160) - c["bg_chrom"][i]).max())))
    return pd.DataFrame(diffs)

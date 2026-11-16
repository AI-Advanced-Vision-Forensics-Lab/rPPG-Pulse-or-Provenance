#!/usr/bin/env python3
"""
m1.py — M1: frequency-band results re-checked WITHOUT stretched windows.

A window is "stretched" when its video had fewer than 160 frames in the analysed file (n_read < 160 in
C/extract/<set>/<key>.npz): c_lib.select_window / the Paper-1 extractors then resampled it to 160 samples, so its true
sampling rate is fps·160/n and every Hz-defined band was mis-placed. M1 drops every video with a stretched window (in that
set) from training AND testing, and reruns the original code unchanged (functions are wrapped, nothing is edited):
  train     c_train.py (D6 fps30 / D7 fps25 / H1 res25 specs) with load_windows filtered → C/raw/M1/tf_iddisj_<set>/...
  j1a       J1a trace-level interventions: D7-equivalent fps25 models retrained on unstretched windows (same code as
            j1.models: night_lib.train_resnet, fixed 30 epochs) and j1.trace on unstretched test windows → M/m1_j1a_*.csv
  j5        J5 one-number band scores (j5.py) without stretched videos → M/m1_j5_<tag>.csv
  bandpower per-window band power fractions (as d_analysis.bandpower: DC excluded; low <0.7, cardiac 0.7–4, high ≥4 Hz,
            capped below 12 Hz at 25 fps) per class and method, all windows vs unstretched only, 1,000-resample CI → M/m1_band_power.csv
  counts    windows / videos removed per set, class and method → M/m1_exclusions.csv
Rate-corrected variant (experiment M1R / m1r_*): ALL videos kept; for a stretched window the band filters (c_train.band) and
band power fractions use the window's true rate = analysed-file rate × 160 / n_frames instead of the nominal rate.
Band models retrained (C/raw/M1R/...), band power (subset "rate_corrected"), J5 scores (M/m1r_j5_*.csv).
G3 (FF++) is not rerun: no FF++ video in the sample has fewer than 160 frames (0 windows removed), so its results cannot change.
"""

import argparse
import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import c_lib as C
import fglib as L

M = L.FG / "M"
SETS = ["fps30", "fps25", "res25", "native", "res_norm", "f_native", "g_native"]


def stretched(set_name):
    out = set()
    for p in (C.CX / "extract" / set_name).glob("*.npz"):
        z = np.load(p)
        if 0 < int(z["n_read"]) < C.N_FRAMES: out.add(str(z["key"]))
    return out


def filter_loader(T):
    """Wrap c_train.load_windows so stretched videos of that set are dropped (train and test)."""
    orig = T.load_windows
    cache = {}
    def lw(set_name, signal):
        if set_name not in cache: cache[set_name] = stretched(set_name)
        return [r for r in orig(set_name, signal) if r[0] not in cache[set_name]]
    T.load_windows = lw


NOMINAL = {"fps30": 30.0, "res_norm": 30.0, "fps25": 25.0, "res25": 25.0}


def eff_rates(set_name):
    """Per video: true sampling rate of its windows = analysed-file fps × 160 / n_frames when stretched, else the rate
    the original analysis used (nominal for fps30/fps25/res25/res_norm, file fps otherwise)."""
    out = {}
    for p in (C.CX / "extract" / set_name).glob("*.npz"):
        z = np.load(p); n = int(z["n_read"])
        base = NOMINAL.get(set_name, float(z["fps"]))
        out[str(z["key"])] = base * C.N_FRAMES / n if 0 < n < C.N_FRAMES else base
    return out


def ratefix_loader(T):
    """Wrap c_train.load_windows: band signals are re-filtered per window with that window's true rate (all videos kept).
    Uses zscore(band(zscore(x))) == zscore(band(x)) (band is linear with the mean restored)."""
    orig = T.load_windows
    cache = {}
    def lw(set_name, signal):
        if "_band" not in signal: return orig(set_name, signal)
        if set_name not in cache: cache[set_name] = eff_rates(set_name)
        base, which = signal.rsplit("_", 1)
        zs = T.zscore
        T.zscore = lambda x: x                          # raw base traces, exactly as c_train's band branch sees them
        try: raw = orig(set_name, base)
        finally: T.zscore = zs
        return [(r[0], r[1], r[2], r[3], r[4], zs(T.band(r[5].astype(np.float32), cache[set_name][r[0]], which))) for r in raw]
    T.load_windows = lw


def redirect_writes(prefix):
    """Route J/j*.csv writes of the wrapped scripts to M/m1_*.csv (originals untouched)."""
    orig = L.write_csv_atomic
    def w(path, df):
        return orig(M / f"{prefix}{path.name}", df)
    L.write_csv_atomic = w
    return orig


def cmd_train(a):
    import c_train as T
    if json.loads(a.spec)["experiment"] == "M1R": ratefix_loader(T)      # rate-corrected variant: all videos kept
    else: filter_loader(T)                                               # drop variant
    sys.argv = ["c_train.py", "--spec", a.spec] + (["--dry"] if a.dry else [])
    T.main()


def cmd_j1a(a):
    import torch
    import j1
    import night_lib as N
    import c_train as T
    filter_loader(T)                                    # N.load_raw → T.load_windows (filtered)
    L.set_determinism(); torch.set_num_threads(2)
    models = {}
    for sig in j1.SIGNALS:
        keys, kinds, methods, splits, Xraw = j1.fps25_arrays(sig)
        X = np.stack([N.zs(x) for x in Xraw]); y = (kinds == "fake").astype(np.float32); tr = splits == "train"
        for sd in j1.seeds(a.dry):
            models[f"D7_fps25_{sig}_s{sd}" + ("_dry" if a.dry else "")] = N.train_resnet(X[tr], y[tr], sd, epochs=1 if a.dry else 30)
    j1.load_resnet = lambda name: models[name]
    redirect_writes("m1_")
    j1.trace(a.dry)


def cmd_j5(a):
    import j5
    excl = {s: stretched(s) for s in ("native", "fps25", "res_norm", "res25", "f_native", "g_native")}
    orig_meta = j5.meta
    j5.meta = lambda s: {k: v for k, v in orig_meta(s).items() if k not in excl.get(s, set())}
    redirect_writes("m1_")
    j5.main(a.sets, a.dry)


def cmd_j5r(a):
    """J5 with the true per-window rate (all videos kept): j5.video_scores logic with fs = eff_rates."""
    import j5, c_stats as CS, night_lib as N
    out = []
    for arg in a.sets:
        s, cat = (arg.split(":") + [None])[:2]
        mt, er = j5.meta(s), eff_rates(s)
        rows = []
        for p in sorted((C.CX / "extract" / s).glob("*.npz")):
            z = np.load(p)
            if str(z["status"]) != "ok" or len(z["windows"]) == 0: continue
            key, kind = str(z["key"]), str(z["kind"])
            if key not in mt: continue
            method, c_ = mt[key]
            if cat and kind == "fake" and c_ != cat: continue
            fs = er[key]; hi = min(12.0, fs / 2)
            r = dict(key=key, method=method if kind == "fake" else "real", label=int(kind == "fake"))
            for sig in ("chrom", "bg_chrom"):
                r[f"{sig}_4_12"] = float(np.mean([N.band_fraction(x.astype(np.float64), fs, 4.0, hi) for x in z[sig]]))
            r["smoothness"] = float(np.mean([np.abs(np.diff((x - x.mean()) / (x.std() + 1e-6))).mean() for x in z["chrom"]]))
            rows.append(r)
        v = pd.DataFrame(rows)
        if a.dry: v = pd.concat([v[v.label == 0].head(20), v[v.label == 1].groupby("method").head(5)]).reset_index(drop=True)
        out += j5.score(v, arg, 50 if a.dry else 1000)
    tag = "_".join(x.replace(":", "-") for x in a.sets) + ("_dry" if a.dry else "")
    L.write_csv_atomic(M / f"m1r_j5_{tag}.csv", pd.DataFrame(out))


def cmd_counts(a):
    rows = []
    for s in SETS:
        for p in (C.CX / "extract" / s).glob("*.npz"):
            z = np.load(p)
            if str(z["status"]) != "ok": continue
            key, kind = str(z["key"]), str(z["kind"])
            rows.append(dict(set=s, kind=kind, method=(key.split("__")[0] if kind == "fake" else "real"), n_windows=len(z["windows"]),
                             stretched=bool(0 < int(z["n_read"]) < C.N_FRAMES)))
    d = pd.DataFrame(rows)
    out = d.groupby(["set", "kind", "method"]).apply(lambda g: pd.Series(dict(
        videos=len(g), videos_removed=int(g.stretched.sum()), windows=int(g.n_windows.sum()),
        windows_removed=int(g[g.stretched].n_windows.sum())))).reset_index()
    out["pct_videos_removed"] = (100 * out.videos_removed / out.videos).round(1)
    M.mkdir(parents=True, exist_ok=True)
    L.write_csv_atomic(M / "m1_exclusions.csv", out)
    print(out.groupby(["set", "kind"])[["videos", "videos_removed", "windows", "windows_removed"]].sum().to_string())


def cmd_bandpower(a):
    rows = []
    for s in ("fps30", "fps25", "res25", "g_native"):
        for p in sorted((C.CX / "extract" / s).glob("*.npz")):
            z = np.load(p)
            if str(z["status"]) != "ok" or len(z["windows"]) == 0: continue
            key, kind = str(z["key"]), str(z["kind"])
            n = int(z["n_read"]); st = bool(0 < n < C.N_FRAMES)
            fs = 30.0 if s == "fps30" else 25.0 if s in ("fps25", "res25") else float(z["fps"])
            cap = 12.0 if s in ("fps25", "res25") else np.inf
            for rate_kind, fsx in (("nominal", fs), ("true", fs * C.N_FRAMES / n if st else fs)):
                f = np.fft.rfftfreq(160, d=1.0 / fsx)
                for sig in ("green", "chrom", "bg_green", "bg_chrom", "rppg"):
                    if sig not in z.files or len(z[sig]) == 0: continue
                    P = np.abs(np.fft.rfft(z[sig] - z[sig].mean(1, keepdims=True), axis=1)) ** 2; P[:, 0] = 0
                    tot = P.sum(1) + 1e-20
                    fr = {b: float((P[:, m].sum(1) / tot).mean()) for b, m in
                          (("low", (f > 0) & (f < 0.7)), ("cardiac", (f >= 0.7) & (f < 4.0)), ("high", (f >= 4.0) & (f < cap)))}
                    rows.append(dict(set=s, signal=sig, key=key, cls=kind, method=(key.split("__")[0] if kind == "fake" else "real"),
                                     stretched=st, rate=rate_kind, **fr))
            if a.dry and len(rows) > 2000: break
    v = pd.DataFrame(rows)
    out = []
    nom = v[v.rate == "nominal"]
    for subset, vv in (("all", nom), ("unstretched", nom[~nom.stretched]), ("rate_corrected", v[v.rate == "true"])):
        for keys, g in list(vv.groupby(["set", "signal", "cls"])) + list(vv[vv.cls == "fake"].groupby(["set", "signal", "method"])):
            for b in ("low", "cardiac", "high"):
                x = g[b].values; rs = np.random.RandomState(2027)
                bs = [rs.choice(x, len(x)).mean() for _ in range(200 if a.dry else 1000)]
                out.append(dict(subset=subset, set=keys[0], signal=keys[1], group=keys[2], band=b, n_videos=len(x),
                                power_fraction=float(x.mean()), ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5))))
    o = pd.DataFrame(out)
    L.write_csv_atomic(M / f"m1_band_power{'_dry' if a.dry else ''}.csv", o)
    print(o[o.group.isin(["real", "fake"])].pivot_table(index=["set", "signal", "group"], columns=["subset", "band"], values="power_fraction").round(3).to_string())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("sets", nargs="*")
    ap.add_argument("--spec"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    M.mkdir(parents=True, exist_ok=True)
    {"train": cmd_train, "j1a": cmd_j1a, "j5": cmd_j5, "j5r": cmd_j5r, "counts": cmd_counts, "bandpower": cmd_bandpower}[a.cmd](a)


if __name__ == "__main__":
    main()

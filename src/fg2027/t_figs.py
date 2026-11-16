#!/usr/bin/env python3
"""
t_figs.py — combined figures for the FG paper built from MATCHED-sampling results only (one window per video, frames 0–159,
identical windowing for reals and fakes). Layout only. Writes results/fg2027/figures_matched/fig_M*.{png,pdf} and
results/fg2027/FIGURES_MATCHED.md (what each figure shows, which files it was built from); the original figures/ and FIGURES.md
are never touched. A figure whose inputs do not exist is listed as pending.
  fig_M1_controls        R1: face / bg / full-frame CHROM, face green, RhythmFormer; plain vs shuffled; bands (low / cardiac / high)
  fig_M2_ladder          R1 TF native / fps25 + T3 res_norm / res25 (face CHROM, green, RhythmFormer) + T3 P3
  fig_M3_causal          T2 J1a (AUC vs intervention) and J1b (AUC per re-encoded variant)
  fig_M4_mechanism       T6 real vs own reenactment (LivePortrait a / a2 / b, TPSMM a / b): plain, shuffled, bands; band power
  fig_M5_source          S2 fraction of each real set called fake; S3 real-vs-real AUC
  fig_M6_clip_fusion     T4 E1 overall AUC per model and protocol; E4 drop-one
  fig_M7_pitfalls        T5 E2 cells; L2 / N2 / O1 removal; O3
"""

import sys
from datetime import datetime, timezone

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fglib as L

FG = L.FG; OUT = FG / "figures_matched"; ENTRIES = []
COND = ["plain", "shuf", "bandlow", "bandcard", "bandhigh12"]; CLAB = ["plain", "shuffled", "<0.7 Hz", "0.7–4 Hz", "4–12 Hz"]
SETS = [("tf_fps25", "TF fps25"), ("tf_native", "TF native*"), ("fs_native", "FS"), ("fr_native", "FR"), ("ff_native", "FF++")]
SIGN = [("chrom", "face CHROM"), ("bg_chrom", "bg CHROM"), ("ff_chrom", "full-frame CHROM"), ("green", "face green"), ("rppg", "RhythmFormer")]


def rel(p): return str(p.relative_to(L.DATA))


def rd(p): return pd.read_csv(p) if p.exists() else None


def save(fig, name, title, shows, sources):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"): fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    plt.close(fig); ENTRIES.append(dict(name=name, title=title, shows=shows, sources=[rel(s) for s in sources], status="ok"))


def pending(name, title, need): ENTRIES.append(dict(name=name, title=title, shows="", sources=[rel(n) for n in need], status="pending"))


def ov(B, proto, model):
    x = B[(B.protocol == proto) & (B.model == model) & (B.method == "overall")]
    return (np.nan, np.nan, np.nan) if x.empty else (x.auc_mean.iloc[0], x.ci_lo.iloc[0], x.ci_hi.iloc[0])


def bars(ax, groups, series, getter, labels, title):
    w = 0.8 / len(series); x = np.arange(len(groups))
    for i, s in enumerate(series):
        v = np.array([getter(g, s) for g in groups], float)
        ax.bar(x + i * w - 0.4 + w / 2, v[:, 0], w, yerr=np.abs(np.vstack([v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]])), capsize=2, label=labels[i])
    ax.set_xticks(x); ax.set_xticklabels([g[1] if isinstance(g, tuple) else g for g in groups], fontsize=8); ax.axhline(0.5, color="grey", lw=0.6, ls="--")
    ax.set_ylim(0.3, 1.02); ax.set_title(title, fontsize=9); ax.set_ylabel("AUC (95% CI)")


# ── print style (IEEE): one column = 3.4 in, two columns = 7 in; ticks / legends >= 7 pt, axis labels >= 8 pt; no titles ──
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]   # dataviz reference categorical order
INK, GRID, REAL = "#3b3b38", "#dcdcd6", "#8a8a85"


def _style(ax):
    ax.tick_params(labelsize=7, colors=INK, length=2, width=0.5)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"): ax.spines[s_].set_linewidth(0.5); ax.spines[s_].set_color(INK)
    ax.yaxis.grid(True, color=GRID, lw=0.4); ax.set_axisbelow(True)


def _legend_top(ax, handles=None, labels=None, ncol=None):
    h, l = (handles, labels) if handles else ax.get_legend_handles_labels()
    ax.legend(h, l, ncol=ncol or len(l), loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=7,
              handlelength=0.9, handletextpad=0.3, columnspacing=0.7, borderaxespad=0.2)


def pbars(ax, groups, series, getter, labels, ylabel="AUC (95% CI)", ylim=(0.3, 1.02), chance=True):
    w = 0.84 / len(series); x = np.arange(len(groups))
    for i, s_ in enumerate(series):
        v = np.array([getter(g, s_) for g in groups], float)
        ax.bar(x + i * w - 0.42 + w / 2, v[:, 0], w, color=PAL[i], edgecolor="white", linewidth=0.5, label=labels[i],
               yerr=np.abs(np.vstack([v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]])), error_kw=dict(lw=0.5, capsize=1.2, capthick=0.5, ecolor=INK))
    ax.set_xticks(x); ax.set_xticklabels([g[1] if isinstance(g, tuple) else g for g in groups])
    if chance: ax.axhline(0.5, color=INK, lw=0.5, ls=(0, (3, 2)))
    ax.set_ylim(*ylim); ax.set_ylabel(ylabel, fontsize=8, color=INK); _style(ax)


def fig_controls():
    f = FG / "R" / "r1_bootstrap.csv"; B = rd(f)
    if B is None: return pending("fig_M1_controls", "Controls (R1)", [f])
    sets = [("tf_fps25", "TF (fps25)"), ("fr_native", "FR"), ("fs_native", "FS"), ("ff_native", "FF++")]
    sig = [("chrom", "Face CHROM"), ("bg_chrom", "Background CHROM"), ("ff_chrom", "Full-frame CHROM"), ("green", "Face green"), ("rppg", "RhythmFormer")]
    cnd = [("shuf", "Shuffled"), ("bandlow", "< 0.7 Hz"), ("bandcard", "0.7-4 Hz"), ("bandhigh12", "4-12 Hz")]
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 4.4))
    pbars(axs[0], sets, sig, lambda g, s_: ov(B, g[0], f"resnet1d_{s_[0]}_plain"), [s_[1] for s_ in sig]); _legend_top(axs[0], ncol=3)
    pbars(axs[1], sets, cnd, lambda g, c: ov(B, g[0], f"resnet1d_chrom_{c[0]}"), [c[1] for c in cnd]); _legend_top(axs[1])
    fig.tight_layout(h_pad=1.2)
    save(fig, "fig_M1_controls", "Controls on matched sampling (R1)",
         "Top: plain traces per region. Bottom: face CHROM shuffled and band-limited. AUC with 95% video-bootstrap CI, 5 seeds; one window (frames 0-159) per video.", [f])


def fig_ladder():
    r1, t3, p3 = FG / "R" / "r1_bootstrap.csv", FG / "T" / "t3_bootstrap.csv", FG / "T" / "t3_p3_results.csv"
    B1, B3, P = rd(r1), rd(t3), rd(p3)
    if B1 is None or B3 is None: return pending("fig_M2_ladder", "Normalization ladder (matched)", [r1, t3, p3])
    steps = [("tf_native", "native", B1), ("tf_fps25", "fps25", B1), ("tf_res_norm", "res_norm", B3), ("tf_res25", "res25", B3)]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw=dict(width_ratios=[3, 2]))
    sig = [("chrom", "face CHROM"), ("green", "face green"), ("rppg", "RhythmFormer")]
    bars(axs[0], [(s[0], s[1]) for s in steps], sig, lambda g, s: ov(dict((x[0], x[2]) for x in steps)[g[0]], g[0], f"resnet1d_{s[0]}_plain"), [s[1] for s in sig],
         "Ladder: native → fps25 → res_norm → res25")
    axs[0].legend(fontsize=7)
    if P is not None:
        axs[1].barh(range(len(P)), P.auc, xerr=np.abs(np.vstack([P.auc - P.ci_lo, P.ci_hi - P.auc])), capsize=2); axs[1].set_yticks(range(len(P)))
        axs[1].set_yticklabels(P.variant, fontsize=7); axs[1].axvline(0.5, color="grey", ls="--", lw=0.6); axs[1].set_xlim(0.3, 1.02); axs[1].set_title("P3 standalone (window 0)", fontsize=9)
    save(fig, "fig_M2_ladder", "Normalization ladder and independent reimplementation (matched)", "R1 / T3 1D ResNet AUC per normalization step; T3 P3 standalone reproduction (window 0 only).", [r1, t3, p3])


def fig_causal():
    a, b = FG / "T" / "t2_j1a_results.csv", FG / "T" / "t2_j1b_results.csv"; A, Bb = rd(a), rd(b)
    if A is None and Bb is None: return pending("fig_M3_causal", "Causal tests (matched)", [a, b])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    if A is not None:
        order = ["none", "real_noise_25pct", "real_noise_50pct", "real_noise_75pct", "real_noise_100pct", "fake_lowpass_8Hz", "fake_lowpass_6Hz", "fake_lowpass_4Hz"]
        for sig, g in A.groupby("signal"):
            g = g.set_index("condition").reindex(order); axs[0].plot(range(len(order)), g.auc_mean, marker="o", label=sig)
        axs[0].set_xticks(range(len(order))); axs[0].set_xticklabels([o.replace("real_noise_", "real+").replace("fake_lowpass_", "fake LP ") for o in order], rotation=40, fontsize=7)
        axs[0].set_ylabel("AUC"); axs[0].axhline(0.5, color="grey", ls="--", lw=0.6); axs[0].legend(fontsize=7); axs[0].set_title("J1a trace interventions (T2 models)", fontsize=9)
    if Bb is not None:
        sigs = sorted(set(Bb.signal)); vs = ["fps25", "j1b_ctl", "j1b_mod"]
        bars(axs[1], sigs, vs, lambda g, v: tuple(Bb[(Bb.signal == g) & (Bb.variant == v)][["auc", "ci_lo", "ci_hi"]].values[0]) if len(Bb[(Bb.signal == g) & (Bb.variant == v)]) else (np.nan,) * 3,
             vs, "J1b re-encoded videos (window 0)"); axs[1].legend(fontsize=7)
    save(fig, "fig_M3_causal", "Causal tests on matched-sampling models (T2)", "J1a: AUC under real 4–12 Hz noise / fake low-pass; J1b: AUC on original, control and modified re-encodes.", [a, b])


def fig_mechanism():
    b, p = FG / "T" / "t6_bootstrap.csv", FG / "T" / "t6_band_power.csv"; B, Pw = rd(b), rd(p)
    if B is None: return pending("fig_M4_mechanism", "Mechanism (T6)", [b, p])
    pairs = [("self_lp_a", "LivePortrait (a)"), ("self_lp_a2", "LivePortrait (a2)"), ("self_lp_b", "LivePortrait (b)"), ("self_tps_a", "TPSMM (a)"), ("self_tps_b", "TPSMM (b)")]
    cnd = [("plain", "Plain"), ("shuf", "Shuffled"), ("bandlow", "< 0.7 Hz"), ("bandcard", "0.7-4 Hz"), ("bandhigh12", "4-12 Hz")]
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 4.8))
    def g(pr, c):
        x = B[(B.protocol == pr[0]) & (B.model == f"resnet1d_chrom_{c[0]}") & (B.method != "real")]
        return (np.nan,) * 3 if x.empty else (x.auc_mean.mean(), x.ci_lo.mean(), x.ci_hi.mean())
    pbars(axs[0], pairs, cnd, g, [c[1] for c in cnd], ylabel="AUC, face CHROM (95% CI)")
    axs[0].tick_params(axis="x", labelrotation=30); [t.set_ha("right") for t in axs[0].get_xticklabels()]; _legend_top(axs[0])
    if Pw is not None:
        x = Pw[(Pw.signal == "chrom") & (Pw.band == "high_4_12")].set_index("version")
        groups = [[("real_full", "Real"), ("a", "LP (a)"), ("a2", "LP (a2)"), ("a_tps", "TPSMM (a)")], [("real_crop", "Real crop"), ("b", "LP (b)")],
                  [("real_crop_tps", "Real crop (TPSMM)"), ("b_tps", "TPSMM (b)")]]
        col = lambda v: REAL if v.startswith("real") else (PAL[1] if v.endswith("tps") else PAL[0])
        pos, labs, xx = 0, [], []
        for grp in groups:
            for v, lab in grp:
                if v in x.index:
                    r = x.loc[v]; axs[1].bar(pos, r.mean_fraction, 0.8, color=col(v), edgecolor="white", linewidth=0.5,
                                            yerr=[[r.mean_fraction - r.ci_lo], [r.ci_hi - r.mean_fraction]], error_kw=dict(lw=0.5, capsize=1.2, capthick=0.5, ecolor=INK))
                    xx.append(pos); labs.append(lab)
                pos += 1
            pos += 0.6
        axs[1].set_xticks(xx); axs[1].set_xticklabels(labs, rotation=35, ha="right"); axs[1].set_ylabel("Share of power in 4-12 Hz", fontsize=8, color=INK); _style(axs[1])
        from matplotlib.patches import Patch
        _legend_top(axs[1], [Patch(color=REAL), Patch(color=PAL[0]), Patch(color=PAL[1])], ["Real", "LivePortrait", "TPSMM"])
    fig.tight_layout(h_pad=1.0)
    save(fig, "fig_M4_mechanism", "Mechanism: two generators, one window per video (T6)",
         "Top: AUC real vs its own self-reenactment (face CHROM), plain, shuffled, band-limited. Bottom: share of face-CHROM power in 4-12 Hz per version, each real next to its reenactments.", [b, p])


def fig_source():
    s2, s3 = FG / "S" / "s2_summary.csv", FG / "S" / "s3_bootstrap.csv"; A, Bs = rd(s2), rd(s3)
    if A is None and Bs is None: return pending("fig_M5_source", "Source detection (matched)", [s2, s3])
    fig, axs = plt.subplots(2, 1, figsize=(3.4, 4.8))
    if A is not None:
        order = [(f, m) for f in ("tf", "cdf") for m in ("chrom", "bg_chrom", "clip_only", "green")]
        nm = {"chrom": "face CHROM", "bg_chrom": "bg CHROM", "clip_only": "CLIP", "green": "face green"}; fam = {"tf": "TF", "cdf": "All 22"}
        A = A.set_index(["family", "model"]).reindex(order).reset_index()
        sets = [("Celeb-real-test", "Celeb-DF test reals"), ("YouTube-real", "YouTube-real"), ("FF++-real", "FF++ real")]; w = 0.27; x = np.arange(len(A))
        for i, (s_, lab) in enumerate(sets):
            axs[0].bar(x + (i - 1) * w, A[f"frac_fake_{s_}"], w, color=PAL[i], edgecolor="white", linewidth=0.5, label=lab)
        axs[0].set_xticks(x); axs[0].set_xticklabels([f"{fam[f]}: {nm[m]}" for f, m in order], rotation=40, ha="right")
        axs[0].set_ylabel("Fraction called fake", fontsize=8, color=INK); axs[0].set_ylim(0, 1.02); _style(axs[0]); _legend_top(axs[0])
    if Bs is not None:
        ms = [("resnet1d_chrom", "Face CHROM"), ("resnet1d_bg_chrom", "Bg CHROM"), ("resnet1d_green", "Face green"), ("resnet1d_rppg", "RhythmFormer"), ("clip_only", "CLIP")]
        pbars(axs[1], [("negctl_a", "Random labels"), ("negctl_b", "Celeb vs\nYouTube"), ("negctl_c", "Celeb vs\nFF++")], ms, lambda g_, m: ov(Bs, g_[0], m[0]),
              [m[1] for m in ms], ylim=(0.3, 1.05)); _legend_top(axs[1], ncol=3)
    fig.tight_layout(h_pad=1.0)
    save(fig, "fig_M5_source", "Source detection under matched sampling (S2, S3)",
         "Top: fraction of held-out real sets called fake at each model's own-test EER threshold (window 0). Bottom: real-vs-real AUC with 95% CI.", [s2, s3])


def fig_clip_fusion():
    e1, e4 = FG / "T" / "root" / "E1_results.csv", FG / "T" / "root" / "e4_drop_one.csv"; E, D = rd(e1), rd(e4)
    if E is None: return pending("fig_M6_clip_fusion", "CLIP vs fusion (T4)", [e1, e4])
    g = E.groupby(["protocol", "model", "seed"]).auc.mean().groupby(["protocol", "model"]).agg(["mean", "std"]).reset_index()
    protos = sorted(set(g.protocol)); models = ["clip_only", "clip_only_mlp", "clip_rppg", "clip_dct", "clip_rppg_dct"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw=dict(width_ratios=[3, 1]))
    w = 0.8 / len(models); x = np.arange(len(protos))
    for i, m in enumerate(models):
        v = [g[(g.protocol == p) & (g.model == m)]["mean"].mean() for p in protos]; e = [g[(g.protocol == p) & (g.model == m)]["std"].mean() for p in protos]
        axs[0].bar(x + i * w - 0.4 + w / 2, v, w, yerr=e, capsize=2, label=m)
    axs[0].set_xticks(x); axs[0].set_xticklabels(protos, rotation=30, fontsize=7); axs[0].set_ylim(0.4, 1.02); axs[0].legend(fontsize=7, ncol=5); axs[0].set_title("E1 (matched cache): AUC ± seed SD", fontsize=9)
    if D is not None:
        dd = D.groupby("protocol")[["base", "drop_rppg", "drop_dct", "drop_clip"]].mean()
        dd.T.plot(kind="bar", ax=axs[1], fontsize=7); axs[1].set_title("E4 drop-one", fontsize=9); axs[1].set_ylim(0.4, 1.02)
    save(fig, "fig_M6_clip_fusion", "CLIP vs fusion on the matched cache (T4)", "E1 per model and protocol; E4 branch drop-one (fusion model).", [e1, e4])


def fig_pitfalls():
    e2, l2, n2, o1, o3 = (FG / "T" / "root" / "E2_results.csv", FG / "T" / "t5_l2_bootstrap.csv", FG / "T" / "t5_n2_bootstrap.csv", FG / "T" / "t5_o1_bootstrap.csv", FG / "T" / "t5_o3_bootstrap.csv")
    E = rd(e2)
    if E is None: return pending("fig_M7_pitfalls", "Evaluation pitfalls (T5)", [e2, l2, n2, o1, o3])
    fig, axs = plt.subplots(1, 2, figsize=(13, 4))
    g = E.groupby(["protocol", "model", "seed"]).auc.mean().groupby(["protocol", "model"]).agg(["mean", "std"]).reset_index()
    protos = ["random_split", "lomo_loose", "lomo_loose_clean", "lomo_strict"]; models = ["rppg_dct", "clip_only", "clip_rppg_dct"]; w = 0.27; x = np.arange(len(protos))
    for i, m in enumerate(models):
        axs[0].bar(x + (i - 1) * w, [g[(g.protocol == p) & (g.model == m)]["mean"].mean() for p in protos], w, yerr=[g[(g.protocol == p) & (g.model == m)]["std"].mean() for p in protos], capsize=2, label=m)
    axs[0].set_xticks(x); axs[0].set_xticklabels(protos, fontsize=7); axs[0].set_ylim(0.4, 1.02); axs[0].legend(fontsize=7); axs[0].set_title("E2 cells (matched cache)", fontsize=9)
    B = pd.concat([d for d in (rd(l2), rd(n2), rd(o1)) if d is not None]) if any(p.exists() for p in (l2, n2, o1)) else None
    if B is not None:
        B = B[(B.method == "overall") & (B.model == "clip_only")]; B = B[B.protocol.str.startswith("gfeval")]
        axs[1].barh(range(len(B)), B.auc_mean, xerr=np.abs(np.vstack([B.auc_mean - B.ci_lo, B.ci_hi - B.auc_mean])), capsize=2)
        axs[1].set_yticks(range(len(B))); axs[1].set_yticklabels(B.protocol, fontsize=7); axs[1].set_xlim(0.5, 1.02); axs[1].set_title("CLIP GF-eval: L2 / N2 / O1 removal", fontsize=9)
    save(fig, "fig_M7_pitfalls", "Evaluation pitfalls on the matched cache (T5)", "E2 protocol cells; CLIP official-protocol overlap removal (L2) with random (N2) and same/cross-label (O1) controls.", [e2, l2, n2, o1, o3])


def fig_spectra():
    f = FG / "U" / "u7_spectra.csv"; D = rd(f)
    if D is None: return pending("fig_M8_spectra", "Averaged power spectra (matched windows)", [f])
    cats = [("TF", "TF (fps25)"), ("FR", "FR"), ("FS", "FS"), ("FF++", "FF++")]; sigs = [("face CHROM", "Face CHROM"), ("background CHROM", "Background CHROM"), ("full-frame CHROM", "Full-frame CHROM")]
    fig, axs = plt.subplots(len(sigs), len(cats), figsize=(7.0, 5.0), sharex=True)
    for i, (sg, slab) in enumerate(sigs):
        for j, (c, clab) in enumerate(cats):
            ax = axs[i, j]; ax.axvspan(0.7, 4.0, color="#ececE6", zorder=0, lw=0)
            for cls, col, lab in (("real", INK, "Real"), ("fake", PAL[0], "Fake")):
                x = D[(D.category == c) & (D.signal == sg) & (D.cls == cls)]
                if x.empty: continue
                ax.plot(x.freq, x["mean"], color=col, lw=1.0, label=lab); ax.fill_between(x.freq, x.ci_lo, x.ci_hi, color=col, alpha=0.2, lw=0)
            ax.set_yscale("log"); ax.set_xlim(0, 12.5); _style(ax); ax.yaxis.grid(False)
            ax.text(0.97, 0.95, clab, transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK)
            if j == 0: ax.set_ylabel(f"{slab}\nnormalised power", fontsize=8, color=INK)
            if i == len(sigs) - 1: ax.set_xlabel("Frequency (Hz)", fontsize=8, color=INK)
    h, l = axs[0, 0].get_legend_handles_labels()
    from matplotlib.patches import Patch
    fig.legend(h + [Patch(color="#ececE6")], l + ["0.7-4 Hz heart-rate band"], ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "fig_M8_spectra", "Averaged power spectra on matched windows (U7a)",
         "Mean normalised power spectrum (95% bootstrap band) of window-0 traces, real vs fake; 0.7-4 Hz shaded. TF at 25 fps; FR, FS, FF++ at native fps.", [f])


def index():
    lines = [f"# Combined figures from MATCHED sampling (generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC)", "",
             "All in `results/fg2027/figures_matched/` (PNG + PDF). Built only from matched-sampling results (one window per video, frames 0–159, "
             "videos < 160 frames excluded). The original figures in `figures/` are unchanged.", ""]
    for e in ENTRIES:
        lines += [f"## {e['name']}", "", f"**{e['title']}.** {e['shows']}" if e["status"] == "ok" else f"**{e['title']}** — pending (inputs missing).", ""]
        if e["status"] == "ok": lines += [f"![{e['name']}](figures_matched/{e['name']}.png)", ""]
        lines += ["Built from: " + ", ".join(f"`{s}`" for s in e["sources"]), ""]
    (FG / "FIGURES_MATCHED.md").write_text("\n".join(lines))


def main():
    for f in (fig_controls, fig_ladder, fig_causal, fig_mechanism, fig_source, fig_clip_fusion, fig_pitfalls, fig_spectra):
        try: f()
        except Exception as e: ENTRIES.append(dict(name=f.__name__, title=f.__name__, shows="", sources=[], status=f"error {type(e).__name__}: {e}"))
    index(); print("\n".join(f"{e['name']}: {e['status']}" for e in ENTRIES))


if __name__ == "__main__":
    main()

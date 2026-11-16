#!/usr/bin/env python3
"""
r6.py — R6 window length.
prov      (a) provenance of the 160-frame window and (b) RhythmFormer's expected input → R/r6_provenance.md (no runs)
check     RhythmFormer at L = 160 from r6_rf.py vs the stored C window-0 waveform (same code; should be identical)
design    counts per length and the comparable sets (R/r6_counts.csv, R/r6_design.json):
            TF fps25: MAIN = one common video set (all videos with >= 160 native frames) at 80 / 128 / 160 frames;
                      SECONDARY = 240 and 320, each on its own (smaller) set — not directly comparable with the main set.
            FF++:     one common set (videos with >= 320 frames) across all five lengths if it keeps >= 50% of the test videos of
                      each class and >= 30 per class; otherwise the longest lengths are dropped from the common set until the rule
                      holds, and the dropped lengths become SECONDARY (own sets).
summary   (c)/(d): validation-identity AUC (plain models; valpreds) chooses the best L per set and signal; test-identity AUC for every
          L with the band split and shuffle; counts per L; conclusion checks per L:
            high > cardiac (face CHROM), shuffle removes the cue (shuffled CI includes 0.5 or AUC < 0.6), background matches face
            (|bg − face| ≤ 0.05) → R/r6_summary.csv, R/r6_selection.csv, R/r6_conclusions.csv
"""

import argparse
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import fglib as L
import r_lib as R

FG = L.FG; RD = FG / "R"
LENS = (80, 128, 160, 240, 320)
SETS = {"fps25": "tf_fps25", "g_native": "ff_native"}
SIGS = ("chrom", "bg_chrom", "ff_chrom", "rppg_r6")

PROV = """# R6 (a, b) — window length: provenance and RhythmFormer's expected input

## (a) How the 160-frame window was chosen

Searched: all Python scripts of the two earlier papers (177 files), their repositories and rerun / audit folders, the dated results
folders `data/results/<date>/` and their JSON files, the experiment log, the project notes and `decisions.md`.

- `N_FRAMES = 160` (or `n_frames=160`, `SEQ_LEN = 160`) is a constant in every extraction / model script from the FIRST commit of the
  Paper-1 repository (`github_paper1` has a single commit, 2652862 "Initial release"; `release/rPPG-TalkingFace-Detector` adds only the
  v2 release commit e87dd83); `git log -G'N_FRAMES|n_frames'` finds no commit that changes it.
- No script, log, JSON or note compares window lengths. The only tuning on record is `data/results/hp_tuning.json`
  (`src/run_experiments.py`, `run_hp_tuning`): learning rate, weight decay and dropout, one at a time, by 5-fold
  StratifiedGroupKFold cross-validation on TRAINING identities only (`split == "train"`, lines 324–325, 226). The window length is not
  one of the swept hyperparameters.
- The project notes document the input as RhythmFormer's `(1, 160, 3, 128, 128)` clip; 160 is RhythmFormer's training chunk
  length (see b). The 160-frame window was therefore inherited from RhythmFormer, not selected on any of our data.
- **Test identities did not influence the choice** (no comparison was ever run). Note for R4: Paper 1's `eval18` experiment
  (`run_experiments.py --experiment eval18`) evaluated on validation + test identities merged; it is not used by any Paper-3 number.

## (b) RhythmFormer's expected input

- Inference config for the checkpoint we use: `configs/infer_configs/UBFC-rPPG_PURE_RHYTHMFORMER.yaml`
  - line 103: `MODEL_PATH:   "PreTrainedModels/UBFC_cross_RhythmFormer.pth"`
  - line 9: `FS: 30`; line 10: `DATASET: UBFC-rPPG`; line 21: `DO_CHUNK: True`; line 22: `CHUNK_LENGTH: 160` (also lines 49, 78)
- Training config: `configs/train_configs/cross/UBFC-rPPG_PURE_RHYTHMFORMER.yaml` — line 5 `EPOCHS: 30`, line 7
  `MODEL_FILE_NAME: UBFC_PURE_RhythmFormer`, line 10 `FS: 30`, line 11 `DATASET: UBFC-rPPG`, line 22 `DO_CHUNK: True`, line 23
  `CHUNK_LENGTH: 160` (line 50 for the validation loader).
- Model definition `neural_methods/model/RhythmFormer.py` line 128: `dim: int = 64, frame: int = 160,` and line 129:
  `image_size: Optional[int] = (160,128,128),` — stored as attributes but not used to reshape the time axis.
- Empirically the released checkpoint runs without retraining on clips of 80, 128, 160, 240 and 320 frames (output length = input
  length). Lengths other than 160 (and frame rates other than 30 fps) are outside its training distribution.
"""


def cmd_prov(a):
    RD.mkdir(parents=True, exist_ok=True); (RD / "r6_provenance.md").write_text(PROV); print("written")


def cmd_check(a):
    rows = []
    for s in SETS:
        for key, (p, kind, method, stem, split, cat) in list(R.video_set(s, 160, need_rf=True, need_rf6=True).items())[:30]:
            x0, x6 = R.rf_window0(s, key, kind, method, stem), R.rf6(s, key, 160)
            rows.append(dict(set=s, key=key, max_abs_diff=float(np.abs(x0 - x6).max())))
    d = pd.DataFrame(rows); L.write_csv_atomic(RD / "r6_rf_check.csv", d); print(d.groupby("set").max_abs_diff.max())


MIN_FRAC, MIN_N = 0.5, 30


def counts_for(s, lens):
    keep = None
    for l_ in lens:
        k = set(R.video_set(s, l_, need_rf=False, need_rf6=True)); keep = k if keep is None else keep & k
    mt = R.meta(s); c = {}
    for k in keep:
        kind, _, _, split, _ = mt[k]; c[(split, kind)] = c.get((split, kind), 0) + 1
    return c


def cmd_design(a):
    import json
    rows, design = [], {}
    for s in SETS:
        own = {l_: counts_for(s, [l_]) for l_ in LENS}
        for l_ in LENS:
            rows.append(dict(set=s, video_set=f"own set (>= {l_} frames)", L=l_, **{f"{sp}_{k}": own[l_].get((sp, k), 0) for sp in ("train", "val", "test") for k in ("real", "fake")}))
        if s == "fps25":
            main = [80, 128, 160]
        else:
            main = list(LENS)
            while len(main) > 1:
                c = counts_for(s, main)
                ok = all(c.get(("test", k), 0) >= max(MIN_N, MIN_FRAC * own[min(main)].get(("test", k), 0)) for k in ("real", "fake"))
                if ok: break
                main = main[:-1]
        c = counts_for(s, main)
        rows.append(dict(set=s, video_set=f"MAIN common set (>= {max(main)} frames), L = {main}", L=max(main),
                         **{f"{sp}_{k}": c.get((sp, k), 0) for sp in ("train", "val", "test") for k in ("real", "fake")}))
        design[s] = dict(main=main, secondary=[l_ for l_ in LENS if l_ not in main])
    d = pd.DataFrame(rows); L.write_csv_atomic(RD / "r6_counts.csv", d)
    (RD / "r6_design.json").write_text(json.dumps(design, indent=1))
    print(d.to_string(index=False)); print(design)


def val_auc(d):
    fs = sorted(d.glob("s*.valpreds.csv"))
    if not fs: return np.nan
    vals = []
    for f in fs:
        v = pd.read_csv(f); reals = v[v.label == 0]
        vals.append(np.nanmean([roc_auc_score(pd.concat([v[v.method == m], reals]).label, pd.concat([v[v.method == m], reals]).prob)
                                for m in sorted(set(v[v.label == 1].method))]))
    return float(np.mean(vals))


def cmd_summary(a):
    import json
    design = json.loads((RD / "r6_design.json").read_text())
    b = pd.read_csv(RD / "r6_bootstrap.csv"); b = b[b.method == "overall"]
    rows = []
    for s, proto in SETS.items():
        main, sec = design[s]["main"], design[s]["secondary"]
        for Lw in main + sec:
            is_main = Lw in main
            pr = f"{proto}_L{Lw}" + (f"_common{max(main)}" if is_main else "")
            for sig in SIGS:
                r = dict(set=s, comparable_set=(f"MAIN: common set >= {max(main)} frames, L in {main}" if is_main else
                                                f"SECONDARY: own set >= {Lw} frames (not directly comparable)"), L=Lw, signal=sig,
                         val_auc_plain=val_auc(FG / "C" / "raw" / "R6" / pr / f"resnet1d_{sig}_plain"))
                for c in ("plain", "shuf", "bandlow", "bandcard", "bandhigh12"):
                    x = b[(b.protocol == pr) & (b.model == f"resnet1d_{sig}_{c}")]
                    if len(x):
                        x = x.iloc[0]; r[f"{c}_auc"] = x.auc_mean; r[f"{c}_sd"] = x.seed_std; r[f"{c}_lo"] = x.ci_lo; r[f"{c}_hi"] = x.ci_hi
                        r["n_test_fake"] = int(x.n_test_fake); r["n_test_real"] = int(x.n_test_real)
                rows.append(r)
    d = pd.DataFrame(rows)
    L.write_csv_atomic(RD / "r6_summary.csv", d)
    # length selection on validation identities only, and only among the lengths of one comparable set
    sel = (d[d.val_auc_plain.notna()].sort_values("val_auc_plain").groupby(["set", "comparable_set", "signal"]).tail(1)
           [["set", "comparable_set", "signal", "L", "val_auc_plain", "plain_auc"]])
    sel = sel[sel.comparable_set.str.startswith("MAIN")]
    L.write_csv_atomic(RD / "r6_selection.csv", sel.rename(columns={"L": "best_L_by_validation", "plain_auc": "test_auc_at_best_L"}))
    con = []
    for (s, v, Lw), g in d.groupby(["set", "comparable_set", "L"]):
        g = g.set_index("signal")
        if "chrom" not in g.index or pd.isna(g.loc["chrom"].get("plain_auc", np.nan)): continue
        c = g.loc["chrom"]
        con.append(dict(set=s, comparable_set=v, L=Lw,
                        high_beats_cardiac=bool(c.get("bandhigh12_auc", np.nan) > c.get("bandcard_auc", np.nan)),
                        shuffle_removes_cue=bool((c.get("shuf_lo", 1) <= 0.5 <= c.get("shuf_hi", 0)) or c.get("shuf_auc", 1) < 0.6),
                        background_matches_face=bool(abs(g.loc["bg_chrom"].get("plain_auc", np.nan) - c.plain_auc) <= 0.05) if "bg_chrom" in g.index else None,
                        face_plain=c.plain_auc, face_high=c.get("bandhigh12_auc"), face_card=c.get("bandcard_auc"), face_shuf=c.get("shuf_auc"),
                        bg_plain=g.loc["bg_chrom"].get("plain_auc") if "bg_chrom" in g.index else None, n_test=f"{c.get('n_test_fake')}/{c.get('n_test_real')}"))
    C_ = pd.DataFrame(con); L.write_csv_atomic(RD / "r6_conclusions.csv", C_)
    # does each conclusion hold at EVERY length within one comparable set?
    hold = (C_.groupby(["set", "comparable_set"])[["high_beats_cardiac", "shuffle_removes_cue", "background_matches_face"]]
            .agg(lambda x: f"{int(x.fillna(False).astype(bool).sum())}/{len(x)} lengths").reset_index())
    L.write_csv_atomic(RD / "r6_conclusions_by_set.csv", hold)
    print(sel.round(3).to_string(index=False)); print(C_.round(3).to_string(index=False)); print(hold.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); RD.mkdir(parents=True, exist_ok=True)
    {"prov": cmd_prov, "check": cmd_check, "design": cmd_design, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()

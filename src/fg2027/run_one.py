#!/usr/bin/env python3
"""
run_one.py — execute ONE run (experiment, protocol, model, seed[, held-out method]).

Writes (atomically, at the very end) under data/results/fg2027/raw/<experiment>/<protocol>/<model>/:
  s<seed>[__<heldout>].csv          experiment, protocol, model, method, category, seed, auc
  s<seed>[__<heldout>].counts.csv   method, n_test_fake, n_test_real_windows, n_test_real_videos
  s<seed>[__<heldout>].json         provenance
Exit codes: 0 ok, 3 = deterministic-algorithm error (pipeline retries with --fallback), 1 other.

Protocols
  iddisj_loose_v2 / iddisj_strict / iddisj_appearance / iddisj_strict_balval / random_split
      train+val+test from one split; early stopping on val AUC (balval: mean of FS/FR/TF val AUCs)
  lomo_loose / lomo_loose_clean / lomo_strict   (--heldout METHOD)
      fixed 30 epochs, no validation (run_lomo_benchmark / run_clip_celebdf_protocols protocol)
  gfeval / gfeval_clean
      FF++ pretrain (30 ep, lr 1e-3) -> Celeb-DF-v2 fine-tune (15 ep, lr 1e-4), val-loss selection
      (run_clip_fusion protocol); test 21 methods
  gfeval_nopretrain / gfeval_nopretrain_clean
      Celeb-DF-v2 fakes + reals, fixed 30 epochs (run_clip_celebdf_protocols direct GF-eval)
  xdata_cdfpp_to_ff     Celeb-DF++ loose identity split train/val -> FF++ 5 methods (run_final exp1)
  xdata_ff_to_cdfv2     FF++ all, fixed 30 epochs -> Celeb-DF-v2 vs all Celeb reals (run_final exp3)
  *_clean: Celeb real videos listed as real in List_of_testing_videos.txt are removed from all
           training/validation data and are the only reals in the test sets.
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

import fglib as L

TESTLIST = L.DATA / "Celeb-DF-v3" / "List_of_testing_videos.txt"


def split_info(name, path=None, note=""):
    d = {"split_rule": name, "note": note}
    if path is not None:
        d.update(split_csv=str(path.relative_to(L.DATA)), split_csv_md5=L.md5(path))
    return d


def testlist_info():
    return {"official_test_list": str(TESTLIST.relative_to(L.DATA)), "official_test_list_md5": L.md5(TESTLIST)}


def branch_analysis(model, tr, test_sets):
    """E4: learned Fusion-B weights + drop-one (branch input replaced by its training-set mean)."""
    means = {"rppg": ("W", tr["W"].mean(0)), "dct": ("D", tr["D"].mean(0)), "clip": ("C", tr["C"].mean(0))}
    out = {"weights": model.get_weights(), "per_method": {}}
    for m, a in test_sets.items():
        r = {"base": L.video_auc(model, a)}
        for br, (k, mu) in means.items():
            b = dict(a); b[k] = np.repeat(mu[None, :], len(a[k]), 0).astype(np.float32)
            r[f"drop_{br}"] = L.video_auc(model, b)
        out["per_method"][m] = r
    return out


def evaluate(model, test_sets):
    aucs, counts = {}, {}
    for m, a in test_sets.items():
        aucs[m] = L.video_auc(model, a)
        c = L.class_counts(a)
        counts[m] = dict(n_test_fake=c["fake"], n_test_real_windows=c["real_windows"],
                         n_test_real_videos=c["real_videos"])
    return aucs, counts


# ── protocol families ─────────────────────────────────────────────────────────

def run_iddisj(spec, ep):
    meta, W, D, C = L.load_cache("celeb")
    p = spec["protocol"]
    if p == "iddisj_loose_v2":
        sp = L.loose_split(meta); si = split_info("loose: first celebrity ID in filename (original split_of)")
    elif p in ("iddisj_strict", "iddisj_strict_balval"):
        sp, path = L.csv_split(meta, "strict"); si = split_info("strict", path)
    elif p == "iddisj_appearance":
        sp, path = L.csv_split(meta, "appearance"); si = split_info("appearance", path)
    elif p == "random_split":
        sp = L.random_split(meta); si = split_info("random 70/15/15 at video level, split seed 2027, identities and methods shared")
    else:
        raise ValueError(p)
    idx = {s: np.where(sp.values == s)[0] for s in ("train", "val", "test")}
    tr, sc = L.assemble(idx["train"], W, D, C, meta)
    va, _ = L.assemble(idx["val"], W, D, C, meta, sc)

    val_score = None
    if p == "iddisj_strict_balval":
        vreal = idx["val"][meta.kind.values[idx["val"]] == "real"]
        vcat = {c: L.assemble(np.concatenate([idx["val"][(meta.kind.values[idx["val"]] == "fake") &
                                                            (meta.category.values[idx["val"]] == c)], vreal]),
                              W, D, C, meta, sc)[0] for c in ("FS", "FR", "TF")}
        def val_score(model):
            r = {f"val_auc_{c}": L.video_auc(model, a) for c, a in vcat.items()}
            r["val_auc"] = float(np.mean(list(r.values())))
            r["val_auc_pooled"] = L.video_auc(model, va)
            return r

    L.seed_all(spec["seed"])
    model = L.MODELS[spec["model"]]().to(L.DEVICE)
    model, tinfo = L.train_early_stop(model, tr, va, spec["seed"], n_epochs=ep, val_score=val_score)
    if p == "iddisj_strict_balval":
        tinfo["selection"] = "best category-balanced val AUC (mean of FS, FR, TF val AUCs), patience 5"

    treal = idx["test"][meta.kind.values[idx["test"]] == "real"]
    tests = {}
    for m in L.ALL_METHODS:
        f = idx["test"][(meta.kind.values[idx["test"]] == "fake") & (meta.method.values[idx["test"]] == m)]
        tests[m] = L.assemble(np.concatenate([f, treal]), W, D, C, meta, sc)[0]
    aucs, counts = evaluate(model, tests)
    extra = {}
    if spec["model"] == "clip_rppg_dct" and p == "iddisj_strict":
        extra["e4_branch_analysis"] = branch_analysis(model, tr, tests)
    return aucs, counts, si, dict(train=L.class_counts(tr), val=L.class_counts(va)), tinfo, extra


def run_lomo(spec, ep):
    meta, W, D, C = L.load_cache("celeb")
    p, ho = spec["protocol"], spec["heldout"]
    fake, real = meta.kind.values == "fake", meta.kind.values == "real"
    meth = meta.method.values
    if p == "lomo_loose":
        tr_idx = np.where((fake & (meth != ho)) | real)[0]
        te_idx = np.where((fake & (meth == ho)) | real)[0]
        si = split_info("LOMO, identities shared, all reals in train and test (as saved runs)")
    elif p == "lomo_loose_clean":
        tl = meta.in_testlist.values.astype(bool)
        tr_idx = np.where((fake & (meth != ho)) | (real & ~tl))[0]
        te_idx = np.where((fake & (meth == ho)) | (real & tl))[0]
        si = split_info("LOMO, identities shared, official test-list reals held out of training")
        si.update(testlist_info())
    elif p == "lomo_strict":
        sp, path = L.csv_split(meta, "strict")
        s = sp.values
        tr_idx = np.where((fake & (meth != ho) & (s == "train")) | (real & (s == "train")))[0]
        te_idx = np.where((fake & (meth == ho) & (s == "test")) | (real & (s == "test")))[0]
        si = split_info("LOMO + strict identity split (train identities only / test identities only)", path)
    else:
        raise ValueError(p)
    tr, sc = L.assemble(tr_idx, W, D, C, meta)
    te, _ = L.assemble(te_idx, W, D, C, meta, sc)
    L.seed_all(spec["seed"])
    model = L.MODELS[spec["model"]]().to(L.DEVICE)
    model, tinfo = L.train_fixed(model, tr, spec["seed"], n_epochs=ep)
    aucs, counts = evaluate(model, {ho: te})
    return aucs, counts, si, dict(train=L.class_counts(tr), val=None), tinfo, {}


def _cdfv2_reals(meta, clean):
    real = meta.kind.values == "real"
    if clean:
        real = real & ~meta.in_testlist.values.astype(bool)
    return np.where(real)[0]


def _gf_tests(meta, W, D, C, sc, clean):
    real = meta.kind.values == "real"
    treal = np.where(real & meta.in_testlist.values.astype(bool))[0] if clean else np.where(real)[0]
    tests = {}
    for m in L.GF_METHODS:
        f = np.where((meta.kind.values == "fake") & (meta.method.values == m))[0]
        tests[m] = L.assemble(np.concatenate([f, treal]), W, D, C, meta, sc)[0]
    return tests


def run_gfeval(spec, ep):
    p = spec["protocol"]; clean = p.endswith("_clean")
    meta, W, D, C = L.load_cache("celeb")
    fm, fW, fD, fC = L.load_cache("ff")
    # stage 1 (run_clip_fusion.build_ff_splits): last 10% of fakes / of sorted real videos -> val
    ff_f = np.where(fm.kind.values == "fake")[0]
    n_fv = max(1, int(len(ff_f) * 0.10))
    ids = sorted(set(fm.loc[fm.kind == "real", "stem"]))
    vids = set(ids[-max(1, int(len(ids) * 0.10)):])
    ff_r = np.where(fm.kind.values == "real")[0]
    r_va = np.array([i for i in ff_r if fm.stem.values[i] in vids], dtype=int)
    r_tr = np.array([i for i in ff_r if fm.stem.values[i] not in vids], dtype=int)
    tr1, sc1 = L.assemble(np.concatenate([ff_f[:-n_fv], r_tr]), fW, fD, fC, fm)
    va1, _ = L.assemble(np.concatenate([ff_f[-n_fv:], r_va]), fW, fD, fC, fm, sc1)
    # stage 2 (run_clip_fusion.build_celeb_splits)
    cf = np.where((meta.kind.values == "fake") & (meta.method.values == "Celeb-DF-v2"))[0]
    n_fv2 = max(1, int(len(cf) * 0.10))
    cr = _cdfv2_reals(meta, clean)
    stems = sorted(set(meta.stem.values[cr]))
    vst = set(stems[-max(1, int(len(stems) * 0.10)):])
    cr_va = np.array([i for i in cr if meta.stem.values[i] in vst], dtype=int)
    cr_tr = np.array([i for i in cr if meta.stem.values[i] not in vst], dtype=int)
    tr2, sc2 = L.assemble(np.concatenate([cf[:-n_fv2], cr_tr]), W, D, C, meta)
    va2, _ = L.assemble(np.concatenate([cf[-n_fv2:], cr_va]), W, D, C, meta, sc2)

    L.seed_all(spec["seed"])
    model = L.MODELS[spec["model"]]().to(L.DEVICE)
    model, t1 = L.train_stage_valloss(model, tr1, va1, spec["seed"], lr=1e-3, n_epochs=ep)
    model, t2 = L.train_stage_valloss(model, tr2, va2, spec["seed"], lr=1e-4, n_epochs=max(1, ep // 2))
    tests = _gf_tests(meta, W, D, C, sc2, clean)
    aucs, counts = evaluate(model, tests)
    si = split_info("GF-eval: FF++ all -> Celeb-DF-v2 fine-tune (last 10% val, as run_clip_fusion) -> 21 methods",
                    note="clean: official test-list reals excluded from fine-tune/val, only they are test reals" if clean
                    else "as-is: test reals = all Celeb reals (~90% also in fine-tuning)")
    if clean: si.update(testlist_info())
    tinfo = dict(stage1=t1, stage2=t2, selected_epoch={"stage1": t1["selected_epoch"], "stage2": t2["selected_epoch"]})
    extra = {}
    if spec["model"] == "clip_rppg_dct" and p == "gfeval":
        extra["e4_branch_analysis"] = branch_analysis(model, tr2, tests)
    return aucs, counts, si, dict(stage1_train=L.class_counts(tr1), stage1_val=L.class_counts(va1),
                                  train=L.class_counts(tr2), val=L.class_counts(va2)), tinfo, extra


def run_gfeval_nopretrain(spec, ep):
    p = spec["protocol"]; clean = p.endswith("_clean")
    meta, W, D, C = L.load_cache("celeb")
    cf = np.where((meta.kind.values == "fake") & (meta.method.values == "Celeb-DF-v2"))[0]
    tr, sc = L.assemble(np.concatenate([cf, _cdfv2_reals(meta, clean)]), W, D, C, meta)
    L.seed_all(spec["seed"])
    model = L.MODELS[spec["model"]]().to(L.DEVICE)
    model, tinfo = L.train_fixed(model, tr, spec["seed"], n_epochs=ep)
    tests = _gf_tests(meta, W, D, C, sc, clean)
    aucs, counts = evaluate(model, tests)
    si = split_info("direct GF-eval: Celeb-DF-v2 fakes + reals, fixed 30 ep (run_clip_celebdf_protocols) -> 21 methods",
                    note="clean: official test-list reals held out" if clean else "as-is: all reals in train and test")
    if clean: si.update(testlist_info())
    return aucs, counts, si, dict(train=L.class_counts(tr), val=None), tinfo, {}


def run_xdata(spec, ep):
    p = spec["protocol"]
    meta, W, D, C = L.load_cache("celeb")
    fm, fW, fD, fC = L.load_cache("ff")
    if p == "xdata_cdfpp_to_ff":
        sp = L.loose_split(meta).values
        tr, sc = L.assemble(np.where(sp == "train")[0], W, D, C, meta)
        va, _ = L.assemble(np.where(sp == "val")[0], W, D, C, meta, sc)
        L.seed_all(spec["seed"])
        model = L.MODELS[spec["model"]]().to(L.DEVICE)
        model, tinfo = L.train_early_stop(model, tr, va, spec["seed"], n_epochs=ep)
        fr = np.where(fm.kind.values == "real")[0]
        tests = {m: L.assemble(np.concatenate([np.where(fm.method.values == m)[0], fr]), fW, fD, fC, fm, sc)[0]
                 for m in L.FF_METHODS}
        si = split_info("train/val: Celeb-DF++ loose identity split, all 22 methods (run_final_experiments exp1); test FF++")
        cnt = dict(train=L.class_counts(tr), val=L.class_counts(va))
    elif p == "xdata_ff_to_cdfv2":
        tr, sc = L.assemble(np.arange(len(fm)), fW, fD, fC, fm)
        L.seed_all(spec["seed"])
        model = L.MODELS[spec["model"]]().to(L.DEVICE)
        model, tinfo = L.train_fixed(model, tr, spec["seed"], n_epochs=ep)
        idx = np.where(((meta.kind.values == "fake") & (meta.method.values == "Celeb-DF-v2")) |
                       (meta.kind.values == "real"))[0]
        tests = {"Celeb-DF-v2": L.assemble(idx, W, D, C, meta, sc)[0]}
        si = split_info("train: all FF++ (run_final_experiments exp3); test: all Celeb-DF-v2 fakes vs all Celeb reals")
        cnt = dict(train=L.class_counts(tr), val=None)
    else:
        raise ValueError(p)
    aucs, counts = evaluate(model, tests)
    return aucs, counts, si, cnt, tinfo, {}


FAMILY = {
    "iddisj_loose_v2": run_iddisj, "iddisj_strict": run_iddisj, "iddisj_appearance": run_iddisj,
    "iddisj_strict_balval": run_iddisj, "random_split": run_iddisj,
    "lomo_loose": run_lomo, "lomo_loose_clean": run_lomo, "lomo_strict": run_lomo,
    "gfeval": run_gfeval, "gfeval_clean": run_gfeval,
    "gfeval_nopretrain": run_gfeval_nopretrain, "gfeval_nopretrain_clean": run_gfeval_nopretrain,
    "xdata_cdfpp_to_ff": run_xdata, "xdata_ff_to_cdfv2": run_xdata,
}


def out_base(spec, root):
    tag = f"s{spec['seed']}" + (f"__{spec['heldout']}" if spec.get("heldout") else "")
    return root / spec["experiment"] / spec["protocol"] / spec["model"] / tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="JSON: experiment, protocol, model, seed[, heldout]")
    ap.add_argument("--dry", action="store_true", help="1 epoch, output to fg2027/dryrun/")
    ap.add_argument("--fallback", action="store_true", help="cudnn-only determinism")
    args = ap.parse_args()
    spec = json.loads(args.spec)
    torch.set_num_threads(2)
    det = L.set_determinism(args.fallback)
    root = L.FG / ("dryrun" if args.dry else "raw")
    base = out_base(spec, root)
    ep = 1 if args.dry else 30
    t0 = time.time()
    try:
        aucs, counts, si, cnt, tinfo, extra = FAMILY[spec["protocol"]](spec, ep)
    except RuntimeError as e:
        if "deterministic" in str(e).lower():
            print(f"DETERMINISM_ERROR: {e}", file=sys.stderr)
            sys.exit(3)
        raise
    cat = lambda m: L.CAT_OF.get(m, "FF")
    rows = pd.DataFrame([dict(experiment=spec["experiment"], protocol=spec["protocol"], model=spec["model"],
                              method=m, category=cat(m), seed=spec["seed"], auc=a) for m, a in aucs.items()])
    cdf = pd.DataFrame([dict(experiment=spec["experiment"], protocol=spec["protocol"], model=spec["model"],
                             method=m, seed=spec["seed"], **c) for m, c in counts.items()])
    valid = [a for a in aucs.values() if not np.isnan(a)]
    prov = dict(
        experiment=spec["experiment"], protocol=spec["protocol"], model=spec["model"],
        method=spec.get("heldout") or "all", seed=spec["seed"], **si,
        scripts_md5=L.script_hashes(),
        hyperparameters=dict(optimizer="AdamW", lr=(("1e-3 stage1 / 1e-4 stage2") if spec["protocol"].startswith("gfeval") and "nopretrain" not in spec["protocol"] else 1e-3),
                             weight_decay=5e-4, batch_size=64, max_epochs=ep, dropout=0.3,
                             loss="BCEWithLogits pos_weight=n_real/n_fake", dct_scaler="StandardScaler fit on train",
                             seeding="torch/numpy/random seeded immediately before model creation and in the train loop",
                             determinism=det, torch_threads=2),
        sample_counts=dict(**cnt, test=counts),
        val_curve=tinfo.get("curve") if "curve" in tinfo else {k: tinfo[k].get("curve") for k in ("stage1", "stage2")},
        selected_epoch=tinfo.get("selected_epoch"), selection=tinfo.get("selection") or
        {k: tinfo[k]["selection"] for k in ("stage1", "stage2") if k in tinfo},
        test_auc_per_method=aucs, test_auc_overall=float(np.mean(valid)) if valid else None,
        extra=extra, dry_run=args.dry, wall_time_s=round(time.time() - t0, 1),
        timestamp_utc=datetime.now(timezone.utc).isoformat(), host=socket.gethostname(),
        torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    )
    L.write_json_atomic(str(base) + ".json", prov)
    L.write_csv_atomic(str(base) + ".counts.csv", cdf)
    L.write_csv_atomic(str(base) + ".csv", rows)       # written last: its presence marks the run done
    print(f"OK {spec} overall={prov['test_auc_overall']} {prov['wall_time_s']}s")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)

#!/usr/bin/env python3
"""
n_l2.py — L2 training with further removal variants (N2, O1). l2.py is not modified; this re-uses its data, model and
training code exactly (same cache rows, Xception store, val rule, early stopping) and only changes WHICH training items
are removed. Official test set fixed.

Variants (removal sets are computed inside the protocol's training pool — gfeval: Celeb-DF-v2 fakes + reals; indata: all):
  N2  rand_tf / rand_fsfr / rand_both   same number of training items as L2's rm_tf / rm_fsfr / rm_both, drawn at random
                                        within each group (each fake method; Celeb-real; YouTube-real) — training-size control
  O1  same       same-label overlap: training FS/FR fakes whose identity pair (either order) occurs among official-test
                 fakes, and training Celeb-real videos sharing an identity with an official-test Celeb-real video
      cross      cross-label overlap: training Celeb-real videos that are the source (TF) / base (FS/FR) of an official-test
                 fake, and training fakes whose source / base real video is an official-test real
      rand_same / rand_cross   matched random removals for same / cross (per group, as above)
Random draws: RandomState(2027) per (protocol, variant), identical across model seeds (paired comparisons).
TF fakes carry a single identity (no pair), so same-label removal touches FS/FR fakes and reals only.
Outputs: C/raw/<N2|O1>/<protocol>_<variant>/<model>/s<seed>.*  + removal counts in the provenance JSON.
"""

import argparse
import json
import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch

import fglib as L
import l2
import night_lib as N

TRUE = ("1.0", "True", "1")


def overlap_sets(it):
    tr, te = it[it.split == "train"], it[it.split == "test"]
    f = lambda d, c: set(d.index[d[c].isin(TRUE)])
    test_real_ids = {i for s in te[te.method == "Celeb-real"].ids for i in s.split("|") if i}
    same = f(tr, "pair_overlap") | set(tr.index[(tr.method == "Celeb-real") & tr.ids.isin(test_real_ids)])
    cross = f(tr, "real_is_tf_source_of_other_split") | f(tr, "real_is_fsfr_base_of_other_split") | f(tr, "tf_source_overlap") | f(tr, "base_overlap")
    l2s = l2.removal_sets(it)
    return {"rm_tf": l2s["rm_tf"], "rm_fsfr": l2s["rm_fsfr"], "rm_both": l2s["rm_both"], "same": same, "cross": cross}


def removal(variant, it, pool, groups, proto):
    """pool: set of training stems in the protocol's pool; groups: stem → group label."""
    sets = overlap_sets(it)
    if variant.startswith("rand_"):
        target = sets["rm_" + variant[5:]] if variant[5:] in ("tf", "fsfr", "both") else sets[variant[5:]]
        target = target & pool
        cnt = pd.Series([groups[s] for s in target]).value_counts() if target else pd.Series(dtype=int)
        rs = np.random.RandomState(2027 + sum(map(ord, proto + variant)))
        out = set()
        for g in sorted(cnt.index):
            cand = sorted(s for s in pool if groups[s] == g)
            out |= set(rs.choice(cand, size=int(cnt[g]), replace=False))
        return out, target
    s = sets[variant] & pool
    return s, s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--spec", required=True); ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(); spec = json.loads(a.spec)
    torch.set_num_threads(2); L.set_determinism()
    exp, proto, variant, model_name, sd = spec["experiment"], spec["protocol"], spec["variant"], spec["model"], spec["seed"]
    meta, W, D, Cc = L.load_cache("celeb")
    it = l2.official(meta)
    split = meta.stem.map(it.split)
    method = meta.method.values
    if proto == "gfeval":
        trmask = (split == "train") & ((meta.kind == "real") | (meta.method == "Celeb-DF-v2"))
        temask = (split == "test") & ((meta.kind == "real") | (meta.method != "Celeb-DF-v2"))
    else:
        trmask, temask = (split == "train"), (split == "test")
    stem_grp = meta.drop_duplicates("stem").set_index("stem").method.to_dict()
    pool = set(meta.stem[trmask])
    rm, target = removal(variant, it, pool, stem_grp, proto)
    trmask = trmask & ~meta.stem.isin(rm)
    # validation carve exactly as l2.py
    tr_stems = sorted(meta.stem[trmask].unique())
    grp = meta.drop_duplicates("stem").set_index("stem").method.reindex(tr_stems).fillna("real").values
    rs = np.random.RandomState(2027); val = set()
    for g in sorted(set(grp)):
        ss = [s for s, gg in zip(tr_stems, grp) if gg == g]
        val |= set(rs.choice(ss, size=max(1, int(round(0.15 * len(ss)))), replace=False)) if len(ss) > 1 else set()
    vamask = trmask & meta.stem.isin(val); trmask = trmask & ~meta.stem.isin(val)
    if a.dry:
        u = meta.stem[trmask].drop_duplicates(); keep = set(u.sample(n=min(3000, len(u)), random_state=0))
        trmask = trmask & meta.stem.isin(keep)
    C = Cc
    if model_name == "xception_only":
        need = meta.stem[trmask | vamask | temask].unique(); xf = l2.xception_feats(need)
        C = np.zeros((len(meta), 2048), np.float32); idx = np.where(trmask | vamask | temask)[0]
        C[idx] = np.stack([xf[s] for s in meta.stem.values[idx]])
    tr, sc = L.assemble(np.where(trmask)[0], W, D, C, meta)
    va, _ = L.assemble(np.where(vamask)[0], W, D, C, meta, sc)
    te, _ = L.assemble(np.where(temask)[0], W, D, C, meta, sc)
    L.seed_all(sd)
    model = (l2.XceptionOnly() if model_name == "xception_only" else L.MODELS[model_name]()).to(L.DEVICE)
    model, info = L.train_early_stop(model, tr, va, sd, n_epochs=1 if a.dry else 30)
    p = torch.sigmoid(L.predict(model, te)).cpu().numpy()
    ti = np.where(temask)[0]
    v = N.video_table(meta.stem.values[ti], meta.kind.values[ti], np.where(meta.kind.values[ti] == "real", "real", method[ti]), p)
    rc = pd.Series([stem_grp[s] for s in rm]).value_counts().to_dict() if rm else {}
    tc = pd.Series([stem_grp[s] for s in target]).value_counts().to_dict() if target else {}
    extra = dict(n_protocol=proto, n_variant=variant, n_pool_videos=len(pool), n_removed=len(rm), removed_per_group=rc,
                 target_overlap_per_group=tc, n_train_videos=int(meta.stem[trmask].nunique()), n_val_videos=int(meta.stem[vamask].nunique()),
                 n_test_videos=int(len(v)), selected_epoch=info.get("selected_epoch"), val_curve=info.get("curve"),
                 design=__doc__.split("Variants")[1].split("Outputs")[0].strip())
    aucs = N.write_run(exp, f"{proto}_{variant}", model_name, sd, v, extra=extra, dry=a.dry)
    print("OK", spec, round(float(np.nanmean(list(aucs.values()))), 4), "removed", len(rm), "train", extra["n_train_videos"])


if __name__ == "__main__":
    main()

"""
r_eval.py — evaluation library for R3 (imbalance metrics), R5 (identity-cluster bootstrap) and R9.

A result "group" = {method: DataFrame(key, label, s<seed>...)} with each method's fakes plus the test reals it was scored
against (for LOMO, each held-out method comes from its own run). Video-level probabilities (mean over windows).
Metrics per method (fake = positive unless stated), then overall = unweighted mean over methods, then mean ± sd over seeds:
  AUC; PR-AUC fake-positive (average precision); PR-AUC real-positive (AP of 1 − p for reals); EER; F1 (fake positive) and
  balanced accuracy at the EER threshold of that method's test set.
Balanced test (pooled over methods): fakes subsampled (stratified by method) to the number of real test videos, 20 subsamples
(RandomState 2027 + i); AUC, PR-AUC (fake-positive) and F1 at the subsample's EER threshold; mean and sd over subsamples
(each subsample value = mean over seeds).
Identity-cluster bootstrap: clusters = identities (Celeb-DF: first celebrity id of the stem — idA for FS/FR, the source celebrity
for TF; FF++: the first video id of the stem, i.e. a fake joins its target video's cluster; YouTube-real: the video). 1,000
replicates resample clusters with replacement (with all their videos), the same draw for every method; statistic = seed-mean of
the mean-over-methods AUC.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

import fglib as L


def cluster_of(key):
    stem = key.split("__", 1)[1] if "__" in key else key
    return stem.split("_")[0]


def load_dir(d, lomo=False):
    """C/raw-style directory with s<seed>[__<heldout>].preds.csv → group dict."""
    files = sorted(d.glob("s*.preds.csv"))
    if not files: return None
    per = {}
    for f in files:
        name = f.name.split(".")[0]; seed = name.split("__")[0]
        x = pd.read_csv(f)
        if "label" not in x: x["label"] = (x.kind == "fake").astype(int)
        x["method"] = np.where(x.label == 0, "real", x.method)
        per.setdefault(seed, []).append(x[["key", "method", "label", "prob"]])
    seeds = sorted(per)
    group = {}
    methods = sorted({m for s in seeds for x in per[s] for m in x.method.unique() if m != "real"})
    for m in methods:
        P = None
        for s in seeds:
            xs = [x for x in per[s] if (x.method == m).any()]
            if not xs: continue
            x = xs[0]; x = x[(x.method == m) | (x.label == 0)][["key", "label", "prob"]].drop_duplicates("key").rename(columns={"prob": s})
            P = x if P is None else P.merge(x, on=["key", "label"])
        if P is not None and P.label.nunique() == 2: group[m] = P.reset_index(drop=True)
    return group


def seeds_of(P): return [c for c in P.columns if c.startswith("s")]


def _m(y, p):
    fpr, tpr, thr = roc_curve(y, p); i = np.argmin(np.abs((1 - tpr) - fpr)); t = thr[i]; eer = (fpr[i] + 1 - tpr[i]) / 2
    pred = p >= t; tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum(); fn = (~pred & (y == 1)).sum(); tn = (~pred & (y == 0)).sum()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1); bacc = 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))
    return dict(auc=roc_auc_score(y, p), prauc_fake=average_precision_score(y, p), prauc_real=average_precision_score(1 - y, -p),
                eer=eer, f1=f1, bal_acc=bacc)


def metrics(group):
    rows = []
    for m, P in group.items():
        for s in seeds_of(P):
            rows.append(dict(method=m, seed=s, n_fake=int((P.label == 1).sum()), n_real=int((P.label == 0).sum()), **_m(P.label.values, P[s].values)))
    d = pd.DataFrame(rows)
    ov = d.groupby("seed")[["auc", "prauc_fake", "prauc_real", "eer", "f1", "bal_acc"]].mean()
    out = {f"{k}_mean": float(ov[k].mean()) for k in ov} | {f"{k}_sd": float(ov[k].std(ddof=0)) for k in ov}
    out.update(n_methods=len(group), n_seeds=len(ov), n_real=int(d.n_real.max()), n_fake_total=int(d.drop_duplicates("method").n_fake.sum()))
    return out, d


def balanced(group, n_sub=20):
    reals = next(iter(group.values()))
    reals = reals[reals.label == 0]
    fakes = pd.concat([P[P.label == 1].assign(method=m) for m, P in group.items()], ignore_index=True)
    seeds = [s for s in seeds_of(reals) if all(s in P for P in group.values())]
    nr = len(reals); res = []
    for i in range(n_sub):
        rs = np.random.RandomState(2027 + i)
        frac = min(1.0, nr / len(fakes))
        sub = pd.concat([g.sample(n=max(1, int(round(len(g) * frac))), random_state=rs) for _, g in fakes.groupby("method")])
        sub = sub.sample(n=min(nr, len(sub)), random_state=rs) if len(sub) > nr else sub
        x = pd.concat([reals, sub], ignore_index=True)
        vals = [_m(x.label.values, x[s].values) for s in seeds]
        res.append({k: np.mean([v[k] for v in vals]) for k in ("auc", "prauc_fake", "f1")})
    r = pd.DataFrame(res)
    return {f"bal_{k}_mean": float(r[k].mean()) for k in r} | {f"bal_{k}_sd": float(r[k].std(ddof=0)) for k in r} | dict(bal_n_per_class=int(nr))


def overall_auc(group, keep=None):
    vals = []
    for m, P in group.items():
        x = P if keep is None else P[P.key.map(lambda k: keep.get(cluster_of(k), 0) > 0)]
        if keep is not None:
            w = x.key.map(lambda k: keep[cluster_of(k)]).values
            x = x.loc[x.index.repeat(w)]
        if x.label.nunique() < 2: continue
        vals.append([roc_auc_score(x.label, x[s]) for s in seeds_of(P)])
    return float(np.mean([np.mean(v) for v in vals])) if vals else np.nan


def cluster_boot(group, B=1000):
    clusters = sorted({cluster_of(k) for P in group.values() for k in P.key})
    rs = np.random.RandomState(2027); bs = []
    for _ in range(B):
        draw = rs.choice(clusters, len(clusters), replace=True)
        keep = pd.Series(draw).value_counts().to_dict()
        bs.append(overall_auc(group, keep))
    bs = np.array([b for b in bs if not np.isnan(b)])
    return dict(cluster_ci_lo=float(np.percentile(bs, 2.5)), cluster_ci_hi=float(np.percentile(bs, 97.5)), n_clusters=len(clusters), n_valid_reps=len(bs))


def video_boot(group, B=1000):
    """Video-level bootstrap (resample videos within method×class; reals shared) for groups without a c_stats CSV."""
    reals_keys = sorted({k for P in group.values() for k in P.key[P.label == 0]})
    rs = np.random.RandomState(2027); bs = []
    fk = {m: P.key[P.label == 1].values for m, P in group.items()}
    for _ in range(B):
        rk = pd.Series(rs.choice(reals_keys, len(reals_keys))).value_counts()
        vals = []
        for m, P in group.items():
            fw = pd.Series(rs.choice(fk[m], len(fk[m]))).value_counts()
            w = P.key.map(lambda k: rk.get(k, 0) if k in rk.index else fw.get(k, 0)).values
            x = P.loc[P.index.repeat(w)]
            if x.label.nunique() == 2: vals.append(np.mean([roc_auc_score(x.label, x[s]) for s in seeds_of(P)]))
        bs.append(np.mean(vals))
    return dict(video_ci_lo=float(np.percentile(bs, 2.5)), video_ci_hi=float(np.percentile(bs, 97.5)))

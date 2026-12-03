"""
Personalization of the logistic stress classifier (RELAX dataset).

For each held-out subject (outer LOSO):
  * the first N_CAL usable EMA windows (chronological) are the calibration period
  * every later window is the test set, IDENTICAL for all k and all models
  * the first k <= N_CAL labels are used to adapt the model

Features are centred on the subject's own calibration-period mean (no labels,
no future data), unlike the whole-record z-score in 02_logistic_classifier.py.

Models (all are MAP logistic regressions with a Gaussian prior):
  generic     population model, no personal labels
  prior_only  personal intercept, NO sensor features (personal base rate)
  intercept   population slopes + personal intercept
  full        personal intercept + personal slopes, shrunk to the population

C and the shrinkage strengths are tuned by simulating the same calibrate-then-
test procedure on inner folds of the training subjects only.

Usage: python 03_personalization.py <outputs dir>
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATS = ["mean_rr", "sdnn", "rmssd", "pnn50", "mean_hr", "sd_hr", "cv_rr",
         "lf", "hf", "lf_hf", "acc_mag_mean", "acc_mag_std", "acc_enmo",
         "acc_active_frac", "acc_axis_std"]
N_CAL, MIN_TEST = 15, 5
KS = [5, 10, 15]
C_GRID = [1e-5, 1e-4, 0.001, 0.01, 0.1, 1]
LAM_B = [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]       # prior precision, personal intercept
LAM_W = [3, 10, 30, 100, 1000, 10000]  # prior precision, personal slopes
MODELS = ["prior_only", "intercept", "full"]


def load(out_dir, window):
    d = pd.read_parquet(os.path.join(out_dir, f"ema_windows_features_{window}min.parquet"))
    d = d[d["mean_rr"].notna()].sort_values(["user", "t_utc"]).reset_index(drop=True)
    d["y"] = (d["ifb_2"] <= 3).astype(int)
    d["order"] = d.groupby("user").cumcount()
    cal_mean = d[d["order"] < N_CAL].groupby("user")[FEATS].mean()
    d[FEATS] = d[FEATS] - cal_mean.reindex(d["user"]).to_numpy()
    return d


def map_fit(X, y, sw, prior, lam):
    """Newton MAP logistic regression; column 0 of X is the intercept."""
    w = prior.copy()
    obj = lambda v: (sw @ (np.logaddexp(0, X @ v) - y * (X @ v))
                     + 0.5 * lam @ (v - prior) ** 2)
    for _ in range(50):
        p = expit(X @ w)
        grad = X.T @ (sw * (p - y)) + lam * (w - prior)
        H = (X * (sw * p * (1 - p))[:, None]).T @ X + np.diag(lam)
        step, t, f0 = np.linalg.solve(H, grad), 1.0, obj(w)
        while obj(w - t * step) > f0 + 1e-10 and t > 1e-4:
            t /= 2
        w = w - t * step
        if np.abs(t * step).max() < 1e-6:
            break
    return w


def fit_generic(d, C):
    prep = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                         StandardScaler())
    X, y = prep.fit_transform(d[FEATS]), d["y"].to_numpy()
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X, y)
    w = np.r_[lr.intercept_, lr.coef_[0]]
    cw = len(y) / (2 * np.bincount(y, minlength=2))   # population class weights
    return prep, w, cw


def design(prep, d):
    return np.c_[np.ones(len(d)), prep.transform(d[FEATS])]


def adapt(kind, X, y, w, cw, lam_b, lam_w):
    """Weights personalized on the calibration rows X, y."""
    sw = cw[y]
    if kind == "prior_only":
        # 0 is the population base rate on the class-balanced scale
        b = map_fit(X[:, :1], y, sw, np.zeros(1), np.array([lam_b]))
        return np.r_[b, np.zeros(len(w) - 1)]
    if kind == "intercept":
        off = X[:, 1:] @ w[1:]
        b = w[0]
        for _ in range(50):
            p = expit(off + b)
            s = (sw @ (p - y) + lam_b * (b - w[0])) / (sw @ (p * (1 - p)) + lam_b)
            b -= np.clip(s, -1, 1)
            if abs(s) < 1e-6:
                break
        return np.r_[b, w[1:]]
    return map_fit(X, y, sw, w, np.r_[lam_b, np.full(len(w) - 1, lam_w)])


def grid(kind):
    return [(b, lw) for b in LAM_B for lw in (LAM_W if kind == "full" else [0])]


def logloss(y, z, cw):
    return cw[y] @ (np.logaddexp(0, z) - y * z)


def tune(train):
    """Choose C, then shrinkage per (model, k), on simulated new subjects."""
    folds = list(GroupKFold(5).split(train, groups=train["user"]))
    best = None
    for C in C_GRID:
        loss, cache = 0.0, []
        for tr, va in folds:
            prep, w, cw = fit_generic(train.iloc[tr], C)
            for _, s in train.iloc[va].groupby("user"):
                if len(s) <= N_CAL:
                    continue
                X, y = design(prep, s), s["y"].to_numpy()
                loss += logloss(y[N_CAL:], X[N_CAL:] @ w, cw)
                cache.append((X, y, w, cw))
        if best is None or loss < best[0]:
            best = (loss, C, cache)
    _, C, cache = best
    lams = {}
    for kind in MODELS:
        for k in KS:
            score = {g: sum(logloss(y[N_CAL:], X[N_CAL:] @ adapt(kind, X[:k], y[:k], w, cw, *g), cw)
                            for X, y, w, cw in cache) for g in grid(kind)}
            lams[kind, k] = min(score, key=score.get)
    return C, lams


def run(d):
    sizes = d.groupby("user").size()
    subjects = sizes[sizes >= N_CAL + MIN_TEST].index
    rows, chosen = [], []
    for u in subjects:
        train, s = d[d["user"] != u], d[d["user"] == u]
        C, lams = tune(train)
        prep, w, cw = fit_generic(train, C)
        X, y = design(prep, s), s["y"].to_numpy()
        out = {"user": u, "y": y[N_CAL:], "generic_k0": expit(X[N_CAL:] @ w)}
        for (kind, k), g in lams.items():
            wp = adapt(kind, X[:k], y[:k], w, cw, *g)
            out[f"{kind}_k{k}"] = expit(X[N_CAL:] @ wp)
            chosen.append({"user": u, "model": kind, "k": k, "C": C,
                           "lam_b": g[0], "lam_w": g[1]})
        rows.append(pd.DataFrame(out))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(chosen)


def within_counts(y, p):
    """(concordant, total) stress/non-stress pairs inside one subject."""
    diff = p[y == 1][:, None] - p[y == 0][None, :]
    return (diff > 0).sum() + 0.5 * (diff == 0).sum(), diff.size


def evaluate(pred, n_boot=2000):
    cols = [c for c in pred.columns if c not in ("user", "y")]
    groups = [g for _, g in pred.groupby("user")]
    ys = [g["y"].to_numpy() for g in groups]
    ps = {c: [g[c].to_numpy() for g in groups] for c in cols}
    wc = {c: np.array([within_counts(y, p) for y, p in zip(ys, ps[c])]) for c in cols}

    def score(c, idx):
        y = np.concatenate([ys[i] for i in idx])
        p = np.concatenate([ps[c][i] for i in idx])
        num, den = wc[c][idx].sum(0)
        return [roc_auc_score(y, p), num / den, balanced_accuracy_score(y, p >= .5),
                f1_score(y, p >= .5, zero_division=0)]

    names = ["auroc", "within_auroc", "bal_acc", "f1"]
    everyone = np.arange(len(groups))
    rng = np.random.default_rng(0)
    draws = [rng.choice(len(groups), len(groups)) for _ in range(n_boot)]
    boot = {c: np.array([score(c, i) for i in draws]) for c in cols}
    point = {c: np.array(score(c, everyone)) for c in cols}
    res = []
    for c in cols:
        r = {"model": c.rsplit("_k", 1)[0], "k": int(c.rsplit("_k", 1)[1])}
        for j, n in enumerate(names):
            r[n] = point[c][j]
            r[n + "_lo"], r[n + "_hi"] = np.percentile(boot[c][:, j], [2.5, 97.5])
        res.append(r)
    diffs = []
    for k in KS:
        for a, b in [(f"intercept_k{k}", "generic_k0"), (f"full_k{k}", "generic_k0"),
                     (f"intercept_k{k}", f"prior_only_k{k}"), (f"full_k{k}", f"prior_only_k{k}"),
                     (f"full_k{k}", f"intercept_k{k}")]:
            for j, n in enumerate(names):
                lo, hi = np.percentile(boot[a][:, j] - boot[b][:, j], [2.5, 97.5])
                diffs.append({"a": a, "b": b, "metric": n,
                              "diff": point[a][j] - point[b][j], "lo": lo, "hi": hi})
    return pd.DataFrame(res), pd.DataFrame(diffs)


def plot(res, path):
    ink, ink2, surf = "#0b0b0b", "#52514e", "#fcfcfb"
    style = {"prior_only": ("#eb6834", "s", "Personal base rate (no sensors)"),
             "intercept": ("#2a78d6", "o", "Generic + personal intercept"),
             "full": ("#1baf7a", "^", "Personal intercept + slopes")}
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True, facecolor=surf)
    for i, win in enumerate((10, 30)):
        r = res[res.window_min == win]
        for j, (m, title) in enumerate([("auroc", "Pooled AUROC"),
                                        ("within_auroc", "Within-person AUROC")]):
            ax = axes[i, j]
            ax.set_facecolor(surf)
            ax.axhline(0.5, color="#9a9890", lw=1, ls="--")
            g0 = r[r.model == "generic"][m].iloc[0]
            for kind, (col, mk, lab) in style.items():
                q = r[r.model == kind].sort_values("k")
                start = 0.5 if kind == "prior_only" else g0
                ax.plot([0, *q.k], [start, *q[m]], color=col, marker=mk, ms=8, lw=2,
                        markeredgecolor=surf, label=lab)
            ax.set_title(f"{title}, {win}-min window", loc="left", fontsize=10, color=ink)
            ax.set_xticks([0, *KS])
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors=ink2)
            if i == 1:
                ax.set_xlabel("Personal labels used (k)", color=ink2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=150)


def main():
    out = sys.argv[1]
    all_res, all_diff, all_pred, all_ch = [], [], [], []
    for win in (10, 30):
        pred, chosen = run(load(out, win))
        res, diff = evaluate(pred)
        p = pred["y"].mean()
        print(f"\n=== {win} min: {pred.user.nunique()} subjects, {len(pred)} test windows, "
              f"stress {p:.3f}, always-stress F1 {2*p/(1+p):.3f}, subjects with both classes "
              f"{(pred.groupby('user').y.nunique() == 2).sum()}")
        print(res.round(3).to_string())
        print(diff[diff.metric.isin(["auroc", "within_auroc"])].round(3).to_string())
        print(chosen.groupby(["model", "k"])[["C", "lam_b", "lam_w"]].median())
        for lst, x in ((all_res, res), (all_diff, diff), (all_pred, pred), (all_ch, chosen)):
            lst.append(x.assign(window_min=win))
    res = pd.concat(all_res)
    res.to_csv(os.path.join(out, "personalization_results.csv"), index=False)
    pd.concat(all_diff).to_csv(os.path.join(out, "personalization_differences.csv"), index=False)
    pd.concat(all_pred).to_csv(os.path.join(out, "personalization_predictions.csv"), index=False)
    pd.concat(all_ch).to_csv(os.path.join(out, "personalization_hyperparams.csv"), index=False)
    plot(res, os.path.join(out, "figures", "personalization.png"))


if __name__ == "__main__":
    main()

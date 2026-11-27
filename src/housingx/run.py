import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, add_features, ensure_data, load_raw, spatial_groups

MODELS = ["linear_regression", "random_forest", "hist_gradient_boosting"]


def make_model(name, seed=0):
    if name == "linear_regression":
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=60, min_samples_leaf=3, max_features=0.5, random_state=seed, n_jobs=1)
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=seed)


def quantile_model(q, seed=0):
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=200, learning_rate=0.06, random_state=seed)


def splits(df, scheme, n_splits=5, seed=0):
    X = df[FEATURES]
    if scheme == "random_kfold":
        return list(KFold(n_splits, shuffle=True, random_state=seed).split(X))
    return list(GroupKFold(n_splits).split(X, groups=spatial_groups(df)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def run(n_splits=5, out_dir="results", data_dir="data", df=None, n_repeats=3):
    if df is None:
        ensure_data(data_dir)
        df = add_features(load_raw(data_dir))
    X, y = df[FEATURES], df["value"].to_numpy()
    out = {"models": {}, "interval_80pct": {}, "permutation_importance_hgb": {}}
    for scheme in ("random_kfold", "spatial_block_kfold"):
        sp = splits(df, scheme, n_splits)
        out["models"][scheme] = {}
        for name in MODELS:
            m_mae, m_rmse, m_r2 = [], [], []
            for tr, te in sp:
                p = make_model(name).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
                m_mae.append(mae(y[te], p))
                m_rmse.append(rmse(y[te], p))
                m_r2.append(r2(y[te], p))
            out["models"][scheme][name] = {
                "mae_usd": {"mean": round(float(np.mean(m_mae))), "std_over_folds": round(float(np.std(m_mae, ddof=1)))},
                "rmse_usd": {"mean": round(float(np.mean(m_rmse))), "std_over_folds": round(float(np.std(m_rmse, ddof=1)))},
                "r2": {"mean": round(float(np.mean(m_r2)), 4), "std_over_folds": round(float(np.std(m_r2, ddof=1)), 4)},
            }
        # nominal 80% interval from 10th and 90th percentile gradient boosting
        cover, width = [], []
        imps = []
        for tr, te in sp:
            lo = quantile_model(0.1).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
            hi = quantile_model(0.9).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
            cover.append(float(np.mean((y[te] >= lo) & (y[te] <= hi))))
            width.append(float(np.mean(hi - lo)))
            model = make_model("hist_gradient_boosting").fit(X.iloc[tr], y[tr])
            pi = permutation_importance(model, X.iloc[te], y[te], n_repeats=n_repeats, random_state=0,
                                        scoring="neg_mean_absolute_error")
            imps.append(pi.importances_mean)
        out["interval_80pct"][scheme] = {
            "coverage_mean": round(float(np.mean(cover)), 4),
            "coverage_std_over_folds": round(float(np.std(cover, ddof=1)), 4),
            "mean_width_usd": round(float(np.mean(width))),
        }
        imp = np.mean(imps, axis=0)
        out["permutation_importance_hgb"][scheme] = {
            f: round(float(v)) for f, v in sorted(zip(FEATURES, imp), key=lambda t: -t[1])
        }
    result = {
        "dataset": "StatLib California housing (Pace and Barry 1997), 1990 Census block groups",
        "n_rows": int(len(df)),
        "share_of_values_at_cap_500001": round(float(np.mean(y >= 500001)), 4),
        "target": "median house value in USD (capped at 500001 in the data)",
        "protocol": f"{n_splits}-fold CV, once with random folds and once with 1 degree x 1 degree geographic blocks held out; "
                    "fixed hyperparameters; importance = increase in MAE (USD) when a feature is shuffled in the held-out fold",
        **out,
    }
    o = Path(out_dir)
    o.mkdir(parents=True, exist_ok=True)
    (o / "results.json").write_text(json.dumps(result, indent=2))
    plot(result, o / "explainability.png")
    return result


def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    names = MODELS
    x = np.arange(len(names))
    for i, scheme in enumerate(("random_kfold", "spatial_block_kfold")):
        axes[0].bar(x + i * 0.35, [result["models"][scheme][n]["mae_usd"]["mean"] for n in names], 0.35, label=scheme)
    axes[0].set_xticks(x + 0.175)
    axes[0].set_xticklabels(names, rotation=15, fontsize=7)
    axes[0].set_ylabel("MAE (USD)")
    axes[0].legend(fontsize=7)
    imp = result["permutation_importance_hgb"]["spatial_block_kfold"]
    axes[1].barh(list(imp)[::-1], list(imp.values())[::-1], color="#4c78a8")
    axes[1].set_title("permutation importance, spatial CV (MAE increase, USD)", fontsize=8)
    axes[1].tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    r = run(a.folds, a.out)
    for scheme, d in r["models"].items():
        for m, s in d.items():
            print(f"{scheme:20s} {m:24s} MAE={s['mae_usd']['mean']} R2={s['r2']['mean']}")


if __name__ == "__main__":
    main()

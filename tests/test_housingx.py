import numpy as np
import pandas as pd
import pytest

from housingx.data import FEATURES, SHA256, add_features, ensure_data, load_raw, sha256_of, spatial_groups
from housingx.run import mae, r2, rmse, run, splits


def synthetic(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame({
        "value": 0.0, "income": rng.uniform(1, 10, n), "age": rng.integers(1, 52, n).astype(float),
        "rooms": rng.uniform(500, 4000, n), "bedrooms": rng.uniform(100, 800, n),
        "population": rng.uniform(300, 3000, n), "households": rng.uniform(100, 1200, n),
        "lat": rng.uniform(32.5, 42, n), "lon": rng.uniform(-124, -114, n),
    })
    raw["value"] = 40000 * raw["income"] + 800 * raw["age"] + 3000 * (raw["lat"] - 32) + rng.normal(0, 8000, n)
    return add_features(raw)


def test_metrics_by_hand():
    y = np.array([1.0, 2.0, 3.0])
    assert mae(y, y + 1) == 1.0 and rmse(y, y + 1) == 1.0
    assert r2(y, y) == 1.0 and r2(y, np.full(3, 2.0)) == pytest.approx(0.0)


def test_spatial_blocks_never_share_a_cell_across_train_and_test():
    df = synthetic()
    groups = spatial_groups(df)
    for tr, te in splits(df, "spatial_block_kfold", 5):
        assert not set(groups[tr]) & set(groups[te])


def test_random_folds_cover_every_row_once():
    df = synthetic()
    seen = np.concatenate([te for _, te in splits(df, "random_kfold", 5)])
    assert sorted(seen) == list(range(len(df)))


def test_synthetic_run_finds_income_as_top_feature(tmp_path):
    r = run(n_splits=3, out_dir=tmp_path, df=synthetic(), n_repeats=2)
    imp = r["permutation_importance_hgb"]["random_kfold"]
    assert next(iter(imp)) == "income"
    assert r["models"]["random_kfold"]["linear_regression"]["r2"]["mean"] > 0.9
    assert 0.5 < r["interval_80pct"]["random_kfold"]["coverage_mean"] < 1.0
    assert (tmp_path / "results.json").exists() and (tmp_path / "explainability.png").exists()


def test_real_data_pinned_and_shaped():
    d = ensure_data("data")
    assert sha256_of(d / "houses.zip") == SHA256
    raw = load_raw(d)
    assert raw.shape == (20640, 9)
    df = add_features(raw)
    assert list(df[FEATURES].columns) == FEATURES and not df.isna().any().any()

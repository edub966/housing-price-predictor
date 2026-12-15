"""Regression tests for the train/predict preprocessing contract.

These use small synthetic frames with the Kaggle column names, so they run
without the competition data.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from housing_model import (  # noqa: E402
    GroupMedianImputer, add_features, build_preprocessor, make_model,
    outlier_mask, split_xy,
)

NUMERIC_ZERO = ["MasVnrArea", "GarageYrBlt", "BsmtFullBath", "BsmtHalfBath",
                "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch",
                "PoolArea", "Fireplaces", "HalfBath"]


def make_frame(n=40, seed=0, neighborhoods=("A", "B", "C"), zoning=("RL", "RM")):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "Id": np.arange(1, n + 1),
        "Neighborhood": rng.choice(neighborhoods, n),
        "MSZoning": rng.choice(zoning, n),
        "PoolQC": [np.nan] * n,
        "LotFrontage": rng.uniform(40, 100, n),
        "TotalBsmtSF": rng.uniform(0, 1500, n),
        "1stFlrSF": rng.uniform(600, 1800, n),
        "2ndFlrSF": rng.uniform(0, 1200, n),
        "YrSold": rng.integers(2006, 2011, n),
        "YearBuilt": rng.integers(1900, 2006, n),
        "FullBath": rng.integers(1, 4, n),
        "GarageArea": rng.uniform(0, 800, n),
        "OverallQual": rng.integers(1, 11, n),
    })
    df["YearRemodAdd"] = df["YearBuilt"]
    for col in NUMERIC_ZERO:
        df[col] = 0
    df["SalePrice"] = (50_000 + 60 * df["1stFlrSF"] + 10_000 * df["OverallQual"]
                       + rng.normal(0, 5_000, n))
    return df


def test_category_codes_come_from_training_rows():
    """The same category must map to the same code regardless of test contents."""
    train = add_features(make_frame(seed=1).drop(columns=["SalePrice", "Id"]))
    prep = build_preprocessor("ordinal").fit(train)
    names = list(prep.get_feature_names_out())
    col = names.index("Neighborhood")

    # A test frame that only contains "C" would have been coded 0 by a
    # LabelEncoder refitted on the test file. It must keep its training code.
    test = train[train["Neighborhood"] == "C"].head(3)
    train_codes = prep.transform(train)[:, col][train["Neighborhood"].to_numpy() == "C"]
    test_codes = prep.transform(test)[:, col]
    assert set(test_codes) == {train_codes[0]}
    assert train_codes[0] == 2.0


def test_unseen_and_missing_categories_are_handled():
    train = add_features(make_frame(seed=2).drop(columns=["SalePrice", "Id"]))
    prep = build_preprocessor("ordinal").fit(train)
    names = list(prep.get_feature_names_out())
    test = train.head(2).copy()
    test.loc[test.index[0], "MSZoning"] = "C (all)"   # unseen
    test.loc[test.index[1], "MSZoning"] = np.nan      # missing
    out = prep.transform(test)
    assert out[0, names.index("MSZoning")] == -1
    assert out[1, names.index("MSZoning")] == -1
    assert not np.isnan(out).any()

    onehot = build_preprocessor("onehot").fit(train)
    assert not np.isnan(onehot.transform(test)).any()


def test_lot_frontage_medians_are_learned_from_fit_rows_only():
    fit_rows = pd.DataFrame({"Neighborhood": ["A", "A", "B"],
                             "LotFrontage": [50.0, 70.0, 90.0]})
    imp = GroupMedianImputer().fit(fit_rows)
    new_rows = pd.DataFrame({"Neighborhood": ["A", "B", "Z"],
                             "LotFrontage": [np.nan, np.nan, np.nan]})
    out = imp.transform(new_rows)["LotFrontage"].tolist()
    # A and B use training medians; unseen Z uses the overall training median.
    assert out == [60.0, 90.0, 70.0]
    # Values present in new rows do not change what was learned.
    imp.transform(pd.DataFrame({"Neighborhood": ["A"], "LotFrontage": [1000.0]}))
    assert imp.group_medians_["A"] == 60.0


def test_add_features_is_row_wise_and_leaves_lot_frontage_missing():
    df = make_frame(n=5, seed=3)
    df.loc[0, "LotFrontage"] = np.nan
    out = add_features(df)
    assert np.isnan(out.loc[0, "LotFrontage"])  # filled later by the pipeline
    assert (out["PoolQC"] == "None").all()
    assert out.loc[1, "TotalSF"] == pytest.approx(
        df.loc[1, "TotalBsmtSF"] + df.loc[1, "1stFlrSF"] + df.loc[1, "2ndFlrSF"])
    # Each row's output depends only on that row.
    pd.testing.assert_frame_equal(add_features(df.iloc[[2]]), out.iloc[[2]])


def test_outlier_rule_only_applies_when_requested():
    df = make_frame(n=10, seed=4)
    df.loc[0, ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF", "SalePrice"]] = [3000, 3000, 1000, 150_000]
    assert outlier_mask(df).tolist() == [True] + [False] * 9
    X_keep, _ = split_xy(df, drop_outliers=False)
    X_drop, _ = split_xy(df, drop_outliers=True)
    assert len(X_keep) == 10 and len(X_drop) == 9


@pytest.mark.parametrize("name", ["linear", "random_forest", "xgboost"])
def test_models_cross_validate_and_predict_on_new_categories(name):
    df = make_frame(n=60, seed=5)
    df.loc[df.sample(10, random_state=0).index, "LotFrontage"] = np.nan
    X, y = split_xy(df, drop_outliers=False)
    params = {"n_estimators": 20} if name != "linear" else {}
    model = make_model(name, **params)
    scores = cross_val_score(model, X, y, cv=3, scoring="neg_root_mean_squared_error")
    assert np.isfinite(scores).all()

    test = add_features(make_frame(n=5, seed=6, neighborhoods=("D",), zoning=("FV",))
                        .drop(columns=["SalePrice", "Id"]))
    preds = model.fit(X, y).predict(test)
    assert preds.shape == (5,) and np.isfinite(preds).all()

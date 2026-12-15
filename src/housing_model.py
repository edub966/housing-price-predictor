"""Reproducible preprocessing and model pipelines for the Ames housing data.

Everything that learns from data (LotFrontage neighbourhood medians, numeric
medians, category codes) lives inside a scikit-learn ``Pipeline`` so that it is
fitted only on the rows passed to ``fit``. Cross-validation therefore refits it
inside every fold, and the Kaggle test file is transformed with the encoders
learned from the training rows instead of being re-encoded on its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "SalePrice"
ID_COL = "Id"

# Columns where NaN means "the house does not have this feature".
NONE_COLS = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
    "BsmtFinType2", "MasVnrType",
]
# Numeric columns where NaN means zero (no veneer, no garage).
ZERO_COLS = ["MasVnrArea", "GarageYrBlt"]

# Data-dependent outlier rule chosen by inspecting the full Kaggle training
# file (two very large homes with unusually low prices, Ids 524 and 1299).
# It is applied to training rows only, never to held-out or Kaggle test rows.
OUTLIER_MIN_TOTAL_SF = 6000
OUTLIER_MAX_PRICE = 200_000


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise cleaning and feature engineering.

    Nothing here is learned from other rows, so it is safe to apply before a
    split. Missing values that need learned statistics are left as NaN for the
    pipeline to fill.
    """
    df = df.copy()
    for col in NONE_COLS:
        if col in df:
            df[col] = df[col].astype(object).fillna("None")
    for col in ZERO_COLS:
        if col in df:
            df[col] = df[col].fillna(0)

    # Basement/garage areas are missing for one or two Kaggle test rows; treat
    # them like the absent feature they describe before deriving totals.
    area_cols = ["TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath", "GarageArea"]
    for col in area_cols:
        if col in df:
            df[col] = df[col].fillna(0)

    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
    df["WasRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
    df["TotalBath"] = (df["FullBath"] + 0.5 * df["HalfBath"]
                       + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"])
    df["TotalPorch"] = (df["OpenPorchSF"] + df["EnclosedPorch"]
                        + df["3SsnPorch"] + df["ScreenPorch"])
    df["HasPool"] = (df["PoolArea"] > 0).astype(int)
    df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
    df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
    df["HasBasement"] = (df["TotalBsmtSF"] > 0).astype(int)
    df["QualityXSize"] = df["OverallQual"] * df["TotalSF"]
    return df


def outlier_mask(df: pd.DataFrame) -> pd.Series:
    """True for rows removed by the documented training-only outlier rule."""
    total_sf = df["TotalBsmtSF"].fillna(0) + df["1stFlrSF"] + df["2ndFlrSF"]
    return (total_sf > OUTLIER_MIN_TOTAL_SF) & (df[TARGET] < OUTLIER_MAX_PRICE)


def split_xy(df: pd.DataFrame, drop_outliers: bool):
    """Return engineered features and log1p target for labelled rows."""
    if drop_outliers:
        df = df.loc[~outlier_mask(df)]
    y = np.log1p(df[TARGET])
    X = add_features(df.drop(columns=[TARGET, ID_COL], errors="ignore"))
    return X, y


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Fill ``column`` with the median of its ``group`` learned during fit.

    Groups unseen during fit, or with no observed values, fall back to the
    overall training median.
    """

    def __init__(self, column: str = "LotFrontage", group: str = "Neighborhood"):
        self.column = column
        self.group = group

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        values = pd.to_numeric(X[self.column], errors="coerce")
        self.global_median_ = float(values.median())
        self.group_medians_ = values.groupby(X[self.group]).median().dropna().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        fill = X[self.group].map(self.group_medians_).astype(float)
        fill = fill.fillna(self.global_median_)
        X[self.column] = pd.to_numeric(X[self.column], errors="coerce").fillna(fill)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def _categorical_selector():
    return make_column_selector(dtype_include=["object", "string", "category"])


def _numeric_selector():
    return make_column_selector(dtype_include="number")


def build_preprocessor(encoding: str = "ordinal") -> Pipeline:
    """Learned preprocessing shared by all models.

    ``ordinal`` gives tree models one integer column per categorical feature,
    with codes learned from training rows only. Categories not seen in
    training (and missing values) map to -1.
    ``onehot`` is used for the linear baseline, where integer codes would
    impose a meaningless order.
    """
    if encoding == "ordinal":
        cat = Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encode", OrdinalEncoder(handle_unknown="use_encoded_value",
                                      unknown_value=-1, dtype=np.float64)),
        ])
        num = SimpleImputer(strategy="median")
    elif encoding == "onehot":
        cat = Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        num = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    else:
        raise ValueError(f"unknown encoding: {encoding}")

    columns = ColumnTransformer(
        [("num", num, _numeric_selector()), ("cat", cat, _categorical_selector())],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("lot_frontage", GroupMedianImputer("LotFrontage", "Neighborhood")),
        ("columns", columns),
    ])


def make_model(name: str, random_state: int = 42, **params) -> Pipeline:
    """Full preprocessing + estimator pipeline."""
    if name == "linear":
        return Pipeline([("prep", build_preprocessor("onehot")),
                         ("model", LinearRegression())])
    if name == "random_forest":
        rf = RandomForestRegressor(n_estimators=params.pop("n_estimators", 100),
                                   random_state=random_state, n_jobs=-1, **params)
        return Pipeline([("prep", build_preprocessor("ordinal")), ("model", rf)])
    if name == "xgboost":
        from xgboost import XGBRegressor

        defaults = dict(n_estimators=1000, learning_rate=0.05, max_depth=3)
        defaults.update(params)
        xgb = XGBRegressor(random_state=random_state, verbosity=0, n_jobs=-1,
                           **defaults)
        return Pipeline([("prep", build_preprocessor("ordinal")), ("model", xgb)])
    raise ValueError(f"unknown model: {name}")

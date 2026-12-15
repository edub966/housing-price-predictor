"""Train, tune and evaluate the housing models with a leakage-free protocol.

Protocol
1. Split the labelled Kaggle ``train.csv`` 80/20 (random_state=42). The 20%
   holdout is used once, at the end, for the reported holdout metrics.
2. Drop the documented outliers from the 80% training portion only.
3. Tune XGBoost with 5-fold cross-validation on the training portion. All
   learned preprocessing is part of the pipeline, so it is refitted per fold.
4. Report cross-validation RMSE for the selected settings and holdout metrics.
5. Optionally refit on every labelled row (minus outliers) and write Kaggle
   predictions. Those predictions are not a leaderboard score until submitted.

All errors and R^2 are computed on log1p(SalePrice). RMSE on that scale is the
same quantity Kaggle reports as RMSLE (up to the +1 offset).

Usage:
    python train.py                      # full grid, writes results/metrics.json
    python train.py --quick              # small grid for a fast smoke run
    python train.py --predict            # also writes outputs/submission.csv
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from housing_model import ID_COL, TARGET, make_model, outlier_mask, split_xy, add_features  # noqa: E402

FULL_GRID = {
    "model__learning_rate": [0.01, 0.05, 0.1],
    "model__max_depth": [3, 4, 5, 6],
    "model__n_estimators": [500, 1000, 2000, 3000],
}
QUICK_GRID = {
    "model__learning_rate": [0.05],
    "model__max_depth": [3, 4],
    "model__n_estimators": [500, 1000],
}
SEED = 42


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def holdout_metrics(model, X, y) -> dict:
    pred = model.predict(X)
    dollars = rmse(np.expm1(y), np.expm1(pred))
    return {"rmse_log": rmse(y, pred), "r2_log": float(r2_score(y, pred)),
            "rmse_dollars": round(dollars, 0)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--quick", action="store_true", help="small tuning grid")
    parser.add_argument("--predict", action="store_true",
                        help="refit on all labelled rows and write Kaggle predictions")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "metrics.json")
    args = parser.parse_args()

    raw = pd.read_csv(args.data_dir / "train.csv")
    train_raw, hold_raw = train_test_split(raw, test_size=0.2, random_state=SEED)

    removed = train_raw.loc[outlier_mask(train_raw), ID_COL].tolist()
    in_holdout = hold_raw.loc[outlier_mask(hold_raw), ID_COL].tolist()
    X_tr, y_tr = split_xy(train_raw, drop_outliers=True)
    X_ho, y_ho = split_xy(hold_raw, drop_outliers=False)
    print(f"train rows {len(X_tr)} (outliers removed: {removed}), "
          f"holdout rows {len(X_ho)} (rule matches kept in holdout: {in_holdout})")

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {
        "protocol": {
            "labelled_rows": len(raw),
            "split": "80/20 train/holdout, random_state=42",
            "training_rows_after_outliers": len(X_tr),
            "holdout_rows": len(X_ho),
            "outliers_removed_from_training_ids": removed,
            "outlier_rule_matches_left_in_holdout_ids": in_holdout,
            "outlier_rule": "TotalSF > 6000 and SalePrice < 200000 "
                            "(chosen by inspecting all labelled rows; applied to training rows only)",
            "cv": "5-fold KFold(shuffle=True, random_state=42) on training rows; "
                  "preprocessing refitted per fold",
            "target": "log1p(SalePrice); rmse_log and r2_log are on this scale",
        },
        "environment": {"python": platform.python_version(), "pandas": pd.__version__,
                        "scikit-learn": sklearn.__version__},
        "models": {},
    }
    try:
        import xgboost
        results["environment"]["xgboost"] = xgboost.__version__
    except ImportError:  # pragma: no cover
        pass

    for name in ["linear", "random_forest"]:
        model = make_model(name, random_state=SEED)
        cv_scores = -cross_val_score(model, X_tr, y_tr, cv=cv,
                                     scoring="neg_root_mean_squared_error")
        model.fit(X_tr, y_tr)
        results["models"][name] = {
            "params": "LinearRegression, one-hot categoricals" if name == "linear"
            else "RandomForestRegressor(n_estimators=100)",
            "cv_rmse_log_mean": float(cv_scores.mean()),
            "cv_rmse_log_std": float(cv_scores.std()),
            "holdout": holdout_metrics(model, X_ho, y_ho),
        }
        print(name, results["models"][name])

    grid = QUICK_GRID if args.quick else FULL_GRID
    start = time.time()
    search = GridSearchCV(make_model("xgboost", random_state=SEED), grid, cv=cv,
                          scoring="neg_root_mean_squared_error", n_jobs=1)
    search.fit(X_tr, y_tr)
    best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    best_idx = search.best_index_
    table = pd.DataFrame(search.cv_results_)[
        ["param_model__learning_rate", "param_model__max_depth",
         "param_model__n_estimators", "mean_test_score", "std_test_score"]]
    table["mean_test_score"] *= -1
    table.columns = ["learning_rate", "max_depth", "n_estimators", "cv_rmse_log", "cv_std"]
    results["models"]["xgboost"] = {
        "tuning_grid": {k.replace("model__", ""): v for k, v in grid.items()},
        "selected_params": best_params,
        "cv_rmse_log_mean": float(-search.cv_results_["mean_test_score"][best_idx]),
        "cv_rmse_log_std": float(search.cv_results_["std_test_score"][best_idx]),
        "holdout": holdout_metrics(search.best_estimator_, X_ho, y_ho),
        "tuning_seconds": round(time.time() - start, 1),
        "grid_results": table.sort_values("cv_rmse_log").round(5).to_dict("records"),
    }
    print("xgboost", {k: v for k, v in results["models"]["xgboost"].items()
                      if k != "grid_results"})

    if args.predict:
        X_all, y_all = split_xy(raw, drop_outliers=True)
        final = make_model("xgboost", random_state=SEED, **best_params).fit(X_all, y_all)
        test = pd.read_csv(args.data_dir / "test.csv")
        X_test = add_features(test.drop(columns=[ID_COL]))
        preds = np.expm1(final.predict(X_test))
        out = ROOT / "outputs" / "submission.csv"
        out.parent.mkdir(exist_ok=True)
        pd.DataFrame({ID_COL: test[ID_COL], TARGET: preds}).to_csv(out, index=False)
        results["kaggle_predictions"] = {
            "file": "outputs/submission.csv (not tracked)",
            "fit_rows": len(X_all), "rows": len(test),
            "submitted": False,
        }
        print(f"wrote {out} ({len(test)} rows); not submitted to Kaggle")

    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

# Housing Price Predictor

Predicts residential home sale prices using the [Kaggle House Prices dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (Ames, Iowa). Trains and compares three regression models — Linear Regression, Random Forest, and XGBoost — with full exploratory data analysis, feature engineering, and hyperparameter tuning.

Kaggle score from the first submission: **0.14146 RMSLE**, ranked 2,731 of 5,023 at the time. That submission came from the original notebook pipeline, which fit category encoders separately on the Kaggle test file (fixed since). Predictions from the current pipeline have not been submitted, so they have no leaderboard score yet.

---

## Results (current pipeline)

All metrics use log1p(SalePrice), so RMSE here is comparable to Kaggle's RMSLE and R² is on the log scale. "CV" is 5-fold cross-validation on the 80% training split. "Holdout" is the untouched 20% split (292 houses), evaluated once.

| Model | CV RMSE | Holdout RMSE | Holdout R² |
|---|---:|---:|---:|
| Linear regression (one-hot categoricals) | 0.1372 | 0.1401 | 0.895 |
| Random forest (100 trees) | 0.1328 | 0.1450 | 0.887 |
| XGBoost (tuned) | **0.1166** | **0.1330** | **0.905** |

XGBoost was tuned by grid search over learning rate {0.01, 0.05, 0.1}, max depth {3, 4, 5, 6} and estimators {500, 1000, 2000, 3000}. The selected setting was learning rate 0.1, depth 3 and 1,000 trees. Settings within the top few were within 0.0003 CV RMSE of each other. Exact numbers, the full grid and library versions are in [`results/metrics.json`](results/metrics.json).

Earlier README numbers (for example R² 0.9167) came from notebook runs where preprocessing was fitted before the split, and the notebook's saved outputs were not produced by one top-to-bottom run. They are superseded by the table above.

---

## What's in this repo

```
housing-price-predictor/
├── data/                  ← not tracked (Kaggle terms)
├── notebooks/
│   └── 01_eda.ipynb       ← exploratory analysis and the original modelling (historical)
├── src/housing_model.py   ← feature engineering and leak-free preprocessing pipelines
├── train.py               ← split, cross-validated tuning, holdout evaluation, predictions
├── tests/                 ← regression tests for the train/predict contract
└── results/metrics.json   ← saved results of the last full run
```

---

## Approach

### 1. Exploratory data analysis
- Identified right-skewed `SalePrice` distribution — applied log transform (`np.log1p`) for modeling
- Found and visualized 19 columns with missing data

### 2. Data cleaning
- Filled `NaN` values in 15 categorical columns with `"None"` (no pool, no garage, etc. — missing meant absent, not unknown)
- Used **group imputation** for `LotFrontage` — filled with the median of each neighborhood rather than the global median. The medians are learned from training rows only and reused for validation and Kaggle rows; unseen neighborhoods fall back to the overall training median
- Removed two extreme outliers (Ids 524 and 1299): large high-quality homes that sold for unusually low prices. The rule (`TotalSF > 6000` and price below $200,000) was chosen by looking at all labelled rows, and it is applied to training rows only, never to the holdout

### 3. Feature engineering
Created 11 new features, computed row by row so they behave the same at train and predict time, including:
- `TotalSF` — combined basement + first + second floor square footage
- `QualityXSize` — interaction term multiplying `OverallQual` × `TotalSF` (captures disproportionate premium for large, high-quality homes)
- `HouseAge` and `RemodAge` — derived from sale year and build/remodel year
- `TotalBath`, `TotalPorch`, and binary flags for pool, garage, fireplace, basement

### 4. Modeling
- All learned preprocessing (neighborhood medians, numeric medians, category codes) lives in a scikit-learn `Pipeline`, so it is fitted only on training rows, refitted inside each cross-validation fold, and reused unchanged for the holdout and Kaggle test rows
- Tree models use ordinal category codes learned from training rows; unseen or missing categories map to -1. The linear baseline uses one-hot encoding
- 80/20 train/holdout split with `random_state=42`; tuning uses only the 80%
- After tuning, `train.py --predict` refits on all labelled rows (minus the two outliers) and writes `outputs/submission.csv`

### 5. Key findings
XGBoost gain-based importances from the tuned model, fitted on the training split. Importances describe what this model relied on, not causal effects, and they shift between correlated features.
- `QualityXSize` (`OverallQual` × `TotalSF`) ranked first by a wide margin, so quality and size together carry most of the signal
- `GarageCars` ranked second
- `CentralAir` ranked third. In Ames, a house without central air is usually older and not updated, so this flag likely stands in for overall update status

---

## Setup

```bash
git clone https://github.com/edub966/housing-price-predictor
cd housing-price-predictor
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download `train.csv` and `test.csv` from the [Kaggle competition page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) and place them in `data/`.

Reproduce the results and tests:
```bash
python train.py              # full grid (about 4 minutes on 4 cores), writes results/metrics.json
python train.py --quick      # small grid for a fast check
python train.py --predict    # also writes outputs/submission.csv (not tracked)
python -m pytest             # 8 tests, no Kaggle data needed
```

The exploratory notebook is still available:
```bash
jupyter lab notebooks/01_eda.ipynb
```

---

## Next Steps

- Better categorical encoding — label encoding is lossy, target encoding would be stronger
- Blending models — averaging XGBoost + Lasso predictions
- More feature engineering — neighborhood median prices, interaction terms


## Stack
Python · pandas · scikit-learn · XGBoost · matplotlib · seaborn

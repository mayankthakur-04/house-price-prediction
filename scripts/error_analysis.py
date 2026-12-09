import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE, TARGET
from src.data.clean import KEEP_SALE_CONDITIONS, LARGE_AREA_LIMIT, filter_training_rows, prepare_features
from src.data.load_data import load_raw_data
from src.data.make_dataset import build_dataset, split_data
from src.features.preprocessing import build_preprocessor


def make_ridge():
    """Ridge on log(1 + price), with the preprocessing pipeline inside."""
    pipe = Pipeline([
        ("preprocess", build_preprocessor(X_train)),
        ("model", Ridge(alpha=10)),
    ])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def summarize(frame, by):
    """Number of houses, typical error and bias for each group."""
    return frame.groupby(by).agg(
        n=("abs_pct", "size"),
        MdAPE=("abs_pct", "median"),
        bias=("signed_pct", "median"),
    ).round(2)


raw = load_raw_data()
X, y = build_dataset()
X_train, X_test, y_train, y_test = split_data(X, y)   # X_test and y_test are NOT used here

# Sale Condition of the kept houses (same row order as X)
condition = filter_training_rows(raw)["Sale Condition"]

# ---------------------------------------------------------------------------
# Part 1: where does Ridge make its biggest errors? (out-of-fold predictions)
# ---------------------------------------------------------------------------
price_bins = pd.qcut(y_train, q=10, labels=False, duplicates="drop")
folds = list(
    StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    .split(X_train, price_bins)
)
oof = cross_val_predict(make_ridge(), X_train, y_train, cv=folds)
true = y_train.to_numpy(dtype=float)

errors = pd.DataFrame({
    "true": true,
    "pred": oof.round(0),
    "signed_pct": (oof - true) / true * 100,
    "abs_pct": np.abs(oof - true) / true * 100,
    "Neighborhood": X_train["Neighborhood"].to_numpy(),
    "Overall Qual": X_train["Overall Qual"].to_numpy(),
    "Gr Liv Area": X_train["Gr Liv Area"].to_numpy(),
    "Sale Condition": condition.loc[X_train.index].to_numpy(),
}, index=X_train.index)

print("10 biggest errors (signed_pct > 0 means the model predicted too high):")
print(errors.sort_values("abs_pct", ascending=False).head(10).round(1).to_string())

by_neighborhood = summarize(errors, "Neighborhood")
print("\nNeighborhoods with at least 20 houses, worst typical error first:")
print(by_neighborhood[by_neighborhood["n"] >= 20].sort_values("MdAPE", ascending=False).head(8).to_string())

print("\nBy sale condition:")
print(summarize(errors, "Sale Condition").to_string())

# ---------------------------------------------------------------------------
# Part 2: what does the model say about the rows we removed?
# The model is trained on normal sales only. These rows are not in train or test.
# ---------------------------------------------------------------------------
is_removed = ~raw["Sale Condition"].isin(KEEP_SALE_CONDITIONS)
is_large_partial = (raw["Sale Condition"] == "Partial") & (raw["Gr Liv Area"] > LARGE_AREA_LIMIT)
removed = raw[is_removed | is_large_partial]

model = make_ridge().fit(X_train, y_train)
removed_pred = model.predict(prepare_features(removed.drop(columns=TARGET)))
removed_true = removed[TARGET].to_numpy(dtype=float)

removed_errors = pd.DataFrame({
    "signed_pct": (removed_pred - removed_true) / removed_true * 100,
    "abs_pct": np.abs(removed_pred - removed_true) / removed_true * 100,
    "group": np.where(
        is_large_partial.loc[removed.index].to_numpy(),
        "Partial above 4000 sq ft",
        removed["Sale Condition"].to_numpy(),
    ),
})

print("\nRemoved rows (positive bias = the sale price was LOWER than the model's market estimate):")
print(summarize(removed_errors, "group").to_string())
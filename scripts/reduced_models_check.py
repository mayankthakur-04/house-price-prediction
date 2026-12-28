"""Dedicated models for the web form.

Each model is trained only on the columns of its form, so it never sees filled-in
(imputed) values during training. Every form is built twice: with BsmtFin SF 1 and with
the total finished basement area. Only the training set is used (cross-validation).
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import RANDOM_STATE
from src.data.make_dataset import build_dataset, split_data
from src.models.final_model import build_final_model
from src.models.forms import FORMS, build_form_frame
from src.models.metrics import report, segment_labels


def failed_gates(row):
    """Names of the business document gates that this row does not meet."""
    checks = {
        "MdAPE <= 8": row["MdAPE"] <= 8,
        "Within10% >= 70": row["Within10%"] >= 70,
        "Low <= 10": row["MdAPE_Low"] <= 10,
        "Mid <= 8": row["MdAPE_Mid"] <= 8,
        "High <= 12": row["MdAPE_High"] <= 12,
    }
    return [name for name, passed in checks.items() if not passed]


X, y = build_dataset()
X_train, X_test, y_train, y_test = split_data(X, y)   # the test set is NOT used here

second_part = (X_train["BsmtFin SF 2"] > 0).mean() * 100
print(f"Houses with a second finished basement part (BsmtFin SF 2 > 0): {second_part:.1f}%")

price_bins = pd.qcut(y_train, q=10, labels=False, duplicates="drop")
folds = list(
    StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    .split(X_train, price_bins)
)

true = y_train.to_numpy(dtype=float)
segments = segment_labels(true)

results, bias = {}, {}
for name, columns in FORMS.items():
    X_form = build_form_frame(X_train, columns)
    model = build_final_model(X_form)     # the blend, built for these columns only
    pred = cross_val_predict(model, X_form, y_train, cv=folds)

    results[name] = report(true, pred)
    signed = (pred - true) / true * 100
    bias[name] = {seg: np.median(signed[segments == seg]) for seg in ["Low", "Mid", "High"]}
    print(f"{name} done")

table = pd.DataFrame(results).T
print("\nDedicated models (5-fold out-of-fold, training set only):")
print(table.round(2).to_string())

print("\nBias, median signed error in % (negative = predicts too low):")
print(pd.DataFrame(bias).T.round(2).to_string())

print("\nGates that are NOT met:")
for name, row in table.iterrows():
    failed = failed_gates(row)
    print(f"  {name}: {', '.join(failed) if failed else 'none'}")

print("\nTotal finished basement minus BsmtFin SF 1, MdAPE in points (positive = total is worse):")
for size in ["10", "14"]:
    diff = (table.loc[f"{size} inputs, total finished basement", "MdAPE"]
            - table.loc[f"{size} inputs, BsmtFin SF 1", "MdAPE"])
    print(f"  {size} inputs: {diff:+.2f}")
print("Rule fixed in advance: use the total finished area unless it is worse by more than 0.2 points.")

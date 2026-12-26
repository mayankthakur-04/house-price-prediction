"""How much accuracy do we lose if the web form asks only for a few inputs?

The model stays the same (the final blend). In the validation houses, every column
that the form does not ask for is set to missing. The preprocessing pipeline then
fills it with the typical value it learned from the training data, which is what the
API will do for a real user. Only the training set is used.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import RANDOM_STATE
from src.data.make_dataset import build_dataset, split_data
from src.models.final_model import build_final_model
from src.models.metrics import report, segment_labels

FORM_8 = [
    "Gr Liv Area", "Overall Qual", "Year Built", "Total Bsmt SF",
    "Overall Cond", "Neighborhood", "Garage Cars", "Lot Area",
]
FORM_10 = FORM_8 + ["BsmtFin SF 1", "Year Remod/Add"]
FORM_14 = FORM_10 + ["Full Bath", "Half Bath", "Bedroom AbvGr", "Kitchen Qual"]
FORMS = {"form with 8 inputs": FORM_8, "form with 10 inputs": FORM_10, "form with 14 inputs": FORM_14}
ALL_INPUTS = "all inputs (71 columns)"


def keep_only(X_val, provided):
    """Simulate a form: the columns that the user does not enter are missing."""
    X_new = X_val.copy()
    for col in X_val.columns:
        if col not in provided:
            X_new[col] = np.nan
    return X_new


X, y = build_dataset()
X_train, X_test, y_train, y_test = split_data(X, y)   # the test set is NOT used here

price_bins = pd.qcut(y_train, q=10, labels=False, duplicates="drop")
folds = list(
    StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    .split(X_train, price_bins)
)

true = y_train.to_numpy(dtype=float)
segments = segment_labels(true)

preds = {name: np.zeros(len(true)) for name in [ALL_INPUTS, *FORMS]}
for i, (fit_idx, val_idx) in enumerate(folds, 1):
    model = build_final_model(X_train)
    model.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])

    X_val = X_train.iloc[val_idx]
    preds[ALL_INPUTS][val_idx] = model.predict(X_val)
    for name, columns in FORMS.items():
        preds[name][val_idx] = model.predict(keep_only(X_val, columns))
    print(f"Fold {i} of {len(folds)} done")

results = {name: report(true, pred) for name, pred in preds.items()}
print("\nMetrics (5-fold out-of-fold, training set only):")
print(pd.DataFrame(results).T.round(2).to_string())

print("\nBias, median signed error in % (negative = predicts too low):")
bias = {}
for name, pred in preds.items():
    signed = (pred - true) / true * 100
    bias[name] = {seg: np.median(signed[segments == seg]) for seg in ["Low", "Mid", "High"]}
print(pd.DataFrame(bias).T.round(2).to_string())

print("\nMdAPE cost compared with all inputs (points):")
full = results[ALL_INPUTS]["MdAPE"]
for name in FORMS:
    print(f"  {name}: +{results[name]['MdAPE'] - full:.2f}")

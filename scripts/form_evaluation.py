"""Test set evaluation of the model that will be deployed (the web form model).

This is the SECOND and LAST use of the test set. The first use was the full model
with 71 columns (scripts/final_evaluation.py). The form and the rule for choosing it
must be fixed with cross-validation BEFORE this script is run. Run it once and do not
change anything after seeing the result. Report both test runs in docs/results.md.
"""
import numpy as np
import pandas as pd

from src.config import RANDOM_STATE
from src.data.make_dataset import build_dataset, split_data
from src.models.baselines import LocalityMedianBaseline
from src.models.final_model import build_final_model
from src.models.forms import FORMS, build_form_frame
from src.models.metrics import report, segment_labels

# Write the chosen form here, for example "14 inputs, total finished basement".
# It is empty on purpose, so that the test set cannot be used by accident.
FINAL_FORM = "14 inputs, total finished basement"


def bootstrap_interval(values, n_boot=2000, seed=RANDOM_STATE):
    """95% interval for the median, by resampling the houses with replacement."""
    rng = np.random.default_rng(seed)
    medians = [
        np.median(rng.choice(values, size=len(values), replace=True))
        for _ in range(n_boot)
    ]
    return np.percentile(medians, [2.5, 97.5])


if FINAL_FORM not in FORMS:
    raise SystemExit(f"Set FINAL_FORM to one of: {list(FORMS)}")

columns = FORMS[FINAL_FORM]

X, y = build_dataset()
X_train, X_test, y_train, y_test = split_data(X, y)
X_form_train = build_form_frame(X_train, columns)
X_form_test = build_form_frame(X_test, columns)

# Train on the full training set using only the form columns, predict the test set once
model = build_final_model(X_form_train)
model.fit(X_form_train, y_train)
pred = model.predict(X_form_test)

baseline = LocalityMedianBaseline().fit(X_form_train, y_train)
baseline_pred = baseline.predict(X_form_test)

true = y_test.to_numpy(dtype=float)
final = report(true, pred)
b2 = report(true, baseline_pred)

print(f"Model: {FINAL_FORM}. Inputs: {columns}")
print(f"Test set size: {len(true)} houses")
print("\nTest set metrics (segments use the percentiles of the test prices):")
print(pd.DataFrame({"Web form model": final, "B2 baseline": b2}).round(2).to_string())

gap_to_b2 = b2["MdAPE"] - final["MdAPE"]
gates = [
    ("MdAPE overall <= 8", final["MdAPE"], final["MdAPE"] <= 8),
    ("Within 10% >= 70", final["Within10%"], final["Within10%"] >= 70),
    ("MdAPE Low <= 10", final["MdAPE_Low"], final["MdAPE_Low"] <= 10),
    ("MdAPE Mid <= 8", final["MdAPE_Mid"], final["MdAPE_Mid"] <= 8),
    ("MdAPE High <= 12", final["MdAPE_High"], final["MdAPE_High"] <= 12),
    ("Beats B2 by at least 3 points", gap_to_b2, gap_to_b2 >= 3),
]
print("\nGates from the business document:")
for name, value, passed in gates:
    print(f"  {'PASS' if passed else 'FAIL'}  {name}  (value: {value:.2f})")
print("  Gate 7 (no data leakage) and the latency gate are checked outside this script.")
print(f"  High segment tiers: target <= 8 -> {'yes' if final['MdAPE_High'] <= 8 else 'no'}, "
      f"stretch <= 5 -> {'yes' if final['MdAPE_High'] <= 5 else 'no'}")

abs_pct = np.abs(pred - true) / true * 100
signed_pct = (pred - true) / true * 100
segments = segment_labels(true)

print("\nMdAPE with 95% bootstrap interval:")
groups = {"overall": np.ones(len(true), dtype=bool), "High": segments == "High"}
for label, mask in groups.items():
    low, high = bootstrap_interval(abs_pct[mask])
    print(f"  {label}: n={mask.sum()}, MdAPE={np.median(abs_pct[mask]):.2f}, "
          f"95% interval=[{low:.2f}, {high:.2f}]")

print("\nShare of predictions within 10%, with 95% bootstrap interval:")
within = (abs_pct <= 10).astype(float) * 100
rng = np.random.default_rng(RANDOM_STATE)
shares = [rng.choice(within, size=len(within), replace=True).mean() for _ in range(2000)]
print(f"  {within.mean():.1f}%, interval=[{np.percentile(shares, 2.5):.1f}, {np.percentile(shares, 97.5):.1f}]")

print("\nBias, median signed error in % (negative = predicts too low):")
for seg in ["Low", "Mid", "High"]:
    print(f"  {seg}: {np.median(signed_pct[segments == seg]):.2f}")

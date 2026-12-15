"""Final evaluation. This is the ONLY script that uses the test set.

Run it once. Do not change the model after seeing the result.
"""
import numpy as np
import pandas as pd

from src.config import RANDOM_STATE
from src.data.make_dataset import build_dataset, split_data
from src.models.baselines import LocalityMedianBaseline
from src.models.final_model import build_final_model, build_ridge_model
from src.models.metrics import report, segment_labels

# Decided with cross-validation BEFORE this script was run: "blend" or "ridge"
FINAL_CHOICE = "blend"


def bootstrap_interval(values, n_boot=2000, seed=RANDOM_STATE):
    """95% interval for the median, by resampling the houses with replacement."""
    rng = np.random.default_rng(seed)
    medians = [
        np.median(rng.choice(values, size=len(values), replace=True))
        for _ in range(n_boot)
    ]
    return np.percentile(medians, [2.5, 97.5])


X, y = build_dataset()
X_train, X_test, y_train, y_test = split_data(X, y)

# Train on the full training set, then predict the test set once
model = build_final_model(X_train) if FINAL_CHOICE == "blend" else build_ridge_model(X_train)
model.fit(X_train, y_train)
pred = model.predict(X_test)

baseline = LocalityMedianBaseline().fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)

true = y_test.to_numpy(dtype=float)
final = report(true, pred)
b2 = report(true, baseline_pred)

print(f"Final model: {FINAL_CHOICE}. Test set size: {len(true)} houses")
print("\nTest set metrics (segments use the percentiles of the test prices):")
print(pd.DataFrame({"Final model": final, "B2 baseline": b2}).round(2).to_string())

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

print("\nBias, median signed error in % (negative = predicts too low):")
for seg in ["Low", "Mid", "High"]:
    print(f"  {seg}: {np.median(signed_pct[segments == seg]):.2f}")

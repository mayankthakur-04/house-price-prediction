import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data.make_dataset import build_dataset, split_data
from src.features.preprocessing import build_preprocessor
from src.models.baselines import LocalityMedianBaseline
from src.models.metrics import mdape, report, segment_labels


def with_log_target(model):
    """Preprocess, train on log(1 + price), convert predictions back with expm1."""
    pipe = Pipeline([
        ("preprocess", build_preprocessor(X_train)),
        ("model", model),
    ])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def bootstrap_interval(values, n_boot=2000, seed=RANDOM_STATE):
    """95% interval for the median, by resampling the houses with replacement."""
    rng = np.random.default_rng(seed)
    medians = [
        np.median(rng.choice(values, size=len(values), replace=True))
        for _ in range(n_boot)
    ]
    return np.percentile(medians, [2.5, 97.5])


# ---------------------------------------------------------------------------
# Data and cross-validation plan
# ---------------------------------------------------------------------------
X, y = build_dataset()
X_train, X_test, y_train, y_test = split_data(X, y)   # X_test and y_test are NOT used here

price_bins = pd.qcut(y_train, q=10, labels=False, duplicates="drop")
folds = list(
    StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    .split(X_train, price_bins)
)

true = y_train.to_numpy(dtype=float)
segments = segment_labels(true)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
models = {
    "B1 global mean": DummyRegressor(strategy="mean"),
    "B2 median per neighborhood": LocalityMedianBaseline(),
    "Ridge": with_log_target(Ridge(alpha=10)),
    "Random Forest": with_log_target(RandomForestRegressor(
        n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE)),
    "Gradient Boosting": with_log_target(GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
        random_state=RANDOM_STATE)),
}

# ---------------------------------------------------------------------------
# Out-of-fold predictions, metrics, fold spread and bias
# ---------------------------------------------------------------------------
oof_store, results, fold_scores, bias, fold_table = {}, {}, {}, {}, {}
for name, model in models.items():
    oof_pred = cross_val_predict(model, X_train, y_train, cv=folds)
    oof_store[name] = oof_pred
    results[name] = report(y_train, oof_pred)

    per_fold = [mdape(true[val], oof_pred[val]) for _, val in folds]
    fold_scores[name] = (np.mean(per_fold), np.std(per_fold))
    fold_table[name] = per_fold

    signed = (oof_pred - true) / true * 100
    bias[name] = {seg: np.median(signed[segments == seg]) for seg in ["Low", "Mid", "High"]}

print("Metrics (5-fold out-of-fold):")
print(pd.DataFrame(results).T.round(2).to_string())

print("\nMdAPE per fold, mean +/- std:")
for name, (mean, std) in fold_scores.items():
    print(f"  {name}: {mean:.2f} +/- {std:.2f}")

print("\nBias, median signed error in % (negative = predicts too low):")
print(pd.DataFrame(bias).T.round(2).to_string())

print("\nMdAPE in each fold:")
fold_names = [f"Fold {i}" for i in range(1, len(folds) + 1)]
print(pd.DataFrame(fold_table, index=fold_names).round(2).to_string())

# Paired comparison: same folds, same houses, so the difference per fold is meaningful
diff = np.array(fold_table["Gradient Boosting"]) - np.array(fold_table["Ridge"])
print("\nGradient Boosting minus Ridge, per fold:", diff.round(2))
print(f"Ridge is better in {int((diff > 0).sum())} of {len(diff)} folds, "
      f"mean difference {diff.mean():.2f}")

# ---------------------------------------------------------------------------
# How noisy are the segment numbers? (Ridge)
# ---------------------------------------------------------------------------
ridge_pred = oof_store["Ridge"]
abs_pct = np.abs(ridge_pred - true) / true * 100

print("\nRidge: MdAPE per segment with 95% bootstrap interval")
for seg in ["Low", "Mid", "High"]:
    values = abs_pct[segments == seg]
    low, high = bootstrap_interval(values)
    print(f"  {seg}: n={len(values)}, MdAPE={np.median(values):.2f}, "
          f"95% interval=[{low:.2f}, {high:.2f}]")

print("\nRidge: MdAPE_High in each fold")
for i, (_, val) in enumerate(folds, 1):
    mask = segments[val] == "High"
    print(f"  Fold {i}: n={mask.sum()}, "
          f"MdAPE_High={mdape(true[val][mask], ridge_pred[val][mask]):.2f}")

# ---------------------------------------------------------------------------
# Leakage sanity test: with a shuffled target there is nothing to learn
# ---------------------------------------------------------------------------
rng = np.random.default_rng(RANDOM_STATE)
y_shuffled = pd.Series(rng.permutation(y_train.to_numpy()), index=y_train.index)
shuffled_pred = cross_val_predict(with_log_target(Ridge(alpha=10)), X_train, y_shuffled, cv=folds)
print("\nMdAPE with a shuffled target (should be bad):",
      round(mdape(y_shuffled, shuffled_pred), 2))
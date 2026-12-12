import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data.make_dataset import build_dataset, split_data
from src.features.preprocessing import build_preprocessor
from src.models.metrics import mdape, report, segment_labels


def make_pipe(model):
    """Preprocessing pipeline followed by one model."""
    return Pipeline([
        ("preprocess", build_preprocessor(X_train)),
        ("model", model),
    ])


def log_target(estimator):
    """Train on log(1 + price). Predictions are converted back with expm1."""
    return TransformedTargetRegressor(regressor=estimator, func=np.log1p, inverse_func=np.expm1)


def make_ridge():
    return make_pipe(Ridge(alpha=3))


def make_gb():
    return make_pipe(GradientBoostingRegressor(
        n_estimators=400, learning_rate=0.08, max_depth=3, min_samples_leaf=3,
        subsample=0.6, max_features=1.0, random_state=RANDOM_STATE))


def bootstrap_interval(values, n_boot=2000, seed=RANDOM_STATE):
    """95% interval for the median, by resampling the houses with replacement."""
    rng = np.random.default_rng(seed)
    medians = [
        np.median(rng.choice(values, size=len(values), replace=True))
        for _ in range(n_boot)
    ]
    return np.percentile(medians, [2.5, 97.5])


X, y = build_dataset()
X_train, X_test, y_train, y_test = split_data(X, y)   # X_test and y_test are NOT used here

price_bins = pd.qcut(y_train, q=10, labels=False, duplicates="drop")
folds = list(
    StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    .split(X_train, price_bins)
)

true = y_train.to_numpy(dtype=float)
segments = segment_labels(true)

# The blend averages the two models on the log scale (one single estimator)
blend_name = "Blend (average of both)"
models = {
    "Ridge (alpha=3)": log_target(make_ridge()),
    "Gradient Boosting (tuned)": log_target(make_gb()),
    blend_name: log_target(VotingRegressor([("ridge", make_ridge()), ("gb", make_gb())])),
}

preds, results, fold_mdape, bias = {}, {}, {}, {}
for name, model in models.items():
    pred = cross_val_predict(model, X_train, y_train, cv=folds)
    preds[name] = pred
    results[name] = report(y_train, pred)
    fold_mdape[name] = np.array([mdape(true[val], pred[val]) for _, val in folds])

    signed = (pred - true) / true * 100
    bias[name] = {seg: np.median(signed[segments == seg]) for seg in ["Low", "Mid", "High"]}

print("Metrics (5-fold out-of-fold):")
print(pd.DataFrame(results).T.round(2).to_string())

print("\nMdAPE in each fold:")
fold_names = [f"Fold {i}" for i in range(1, len(folds) + 1)]
print(pd.DataFrame(fold_mdape, index=fold_names).round(2).to_string())
print("\nMean +/- std over folds:")
for name, values in fold_mdape.items():
    print(f"  {name}: {values.mean():.2f} +/- {values.std():.2f}")

print("\nBias, median signed error in % (negative = predicts too low):")
print(pd.DataFrame(bias).T.round(2).to_string())

print("\nHigh segment (expensive houses): MdAPE with 95% bootstrap interval")
for name, pred in preds.items():
    abs_pct = np.abs(pred - true) / true * 100
    values = abs_pct[segments == "High"]
    low, high = bootstrap_interval(values)
    print(f"  {name}: n={len(values)}, MdAPE={np.median(values):.2f}, "
          f"95% interval=[{low:.2f}, {high:.2f}]")

print("\nPaired comparison with the blend (positive = blend is better):")
for name in ["Ridge (alpha=3)", "Gradient Boosting (tuned)"]:
    diff = fold_mdape[name] - fold_mdape[blend_name]
    print(f"  {name} minus blend, per fold: {diff.round(2)}  "
          f"-> blend better in {int((diff > 0).sum())} of {len(diff)} folds, "
          f"mean difference {diff.mean():.2f}")


def paired_bootstrap(err_a, err_b, n_boot=2000, seed=RANDOM_STATE):
    """95% interval for median(err_a) - median(err_b), on the same resampled houses."""
    rng = np.random.default_rng(seed)
    n = len(err_a)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs.append(np.median(err_a[idx]) - np.median(err_b[idx]))
    return np.percentile(diffs, [2.5, 97.5])


abs_err = {name: np.abs(pred - true) / true * 100 for name, pred in preds.items()}
groups = {"overall": np.ones(len(true), dtype=bool), "High segment": segments == "High"}

print("\nPaired bootstrap: MdAPE of the model minus MdAPE of the blend")
print("(interval completely above 0 = the blend is better)")
for name in ["Ridge (alpha=3)", "Gradient Boosting (tuned)"]:
    for label, mask in groups.items():
        low, high = paired_bootstrap(abs_err[name][mask], abs_err[blend_name][mask])
        print(f"  {name}, {label}: 95% interval=[{low:.2f}, {high:.2f}]")
"""Train the web form model, save it, and write the files that the API needs.

Run from the project root:   python -m src.models.train

The model is trained on the TRAINING set only. This is the same model that was
evaluated once on the test set (docs/results.md).
"""
import json
import platform
import subprocess
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold

from src.config import MODELS_DIR, PROJECT_ROOT, RANDOM_STATE
from src.data.make_dataset import build_dataset, split_data
from src.models.final_model import build_final_model
from src.models.forms import FORMS, build_form_frame
from src.models.metrics import mdape
from src.models.noise import add_noise

FORM_NAME = "14 inputs, total finished basement"
MODEL_FILE = MODELS_DIR / "house_price_model.joblib"
RANGES_FILE = MODELS_DIR / "feature_ranges.json"
INFO_FILE = MODELS_DIR / "model_info.json"

ALL_MISTAKES = ["ratings", "areas", "years", "counts"]


def git_commit():
    """The commit that the code is at, or "unknown" if git is not available."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=PROJECT_ROOT, check=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def describe_inputs(X_form):
    """Range of every number input and the allowed values of every text input."""
    description = {}
    for col in X_form.columns:
        values = X_form[col]
        if pd.api.types.is_numeric_dtype(values):
            description[col] = {
                "type": "number",
                "min": float(values.min()),
                "max": float(values.max()),
                "p01": float(values.quantile(0.01)),
                "p99": float(values.quantile(0.99)),
            }
        else:
            description[col] = {
                "type": "category",
                "allowed": sorted(values.dropna().unique().tolist()),
            }
    return description


def ratio_quantiles(true, pred):
    """Quantiles of (real price / predicted price). They give the width of a price range."""
    ratio = true / pred
    return {f"q{int(q * 100):02d}": float(np.quantile(ratio, q)) for q in (0.05, 0.10, 0.50, 0.90, 0.95)}


def main():
    columns = FORMS[FORM_NAME]
    X, y = build_dataset()
    X_train, X_test, y_train, y_test = split_data(X, y)    # the test set is NOT used here
    X_form = build_form_frame(X_train, columns)
    true = y_train.to_numpy(dtype=float)

    # 1. Out-of-fold predictions (training set only), with clean and with mistaken inputs
    price_bins = pd.qcut(y_train, q=10, labels=False, duplicates="drop")
    folds = list(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        .split(X_form, price_bins)
    )
    pred_clean = np.zeros(len(true))
    pred_mistakes = np.zeros(len(true))
    for number, (fit_idx, val_idx) in enumerate(folds):
        fold_model = build_final_model(X_form)
        fold_model.fit(X_form.iloc[fit_idx], y_train.iloc[fit_idx])
        X_val = X_form.iloc[val_idx]
        pred_clean[val_idx] = fold_model.predict(X_val)
        rng = np.random.default_rng(RANDOM_STATE + number)
        pred_mistakes[val_idx] = fold_model.predict(add_noise(X_val, ALL_MISTAKES, rng))
        print(f"Fold {number + 1} of {len(folds)} done")

    # 2. The final model: all training houses
    model = build_final_model(X_form)
    model.fit(X_form, y_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)

    # 3. Files for the API
    RANGES_FILE.write_text(json.dumps(describe_inputs(X_form), indent=2))

    info = {
        "form": FORM_NAME,
        "input_columns": columns,
        "target": "SalePrice in US dollars. The model predicts log(1 + price) and converts back.",
        "trained_on_houses": int(len(X_form)),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "random_state": RANDOM_STATE,
        "versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "cross_validation_mdape": {
            "clean_inputs": mdape(true, pred_clean),
            "with_user_mistakes": mdape(true, pred_mistakes),
        },
        "price_range": {
            "rule": "range = predicted price * [q10, q90], where q is a quantile of "
                    "(real price / predicted price) in out-of-fold predictions. It is an 80% range.",
            "ratio_quantiles_clean_inputs": ratio_quantiles(true, pred_clean),
            "ratio_quantiles_with_user_mistakes": ratio_quantiles(true, pred_mistakes),
            "note": "The mistake sizes are assumptions (src/models/noise.py).",
        },
    }
    INFO_FILE.write_text(json.dumps(info, indent=2))

    size_mb = MODEL_FILE.stat().st_size / 1_000_000
    print(f"\nSaved: {MODEL_FILE.name} ({size_mb:.1f} MB), {RANGES_FILE.name}, {INFO_FILE.name}")
    print("Cross-validation MdAPE, clean inputs:", round(info["cross_validation_mdape"]["clean_inputs"], 2))
    print("Cross-validation MdAPE, with user mistakes:", round(info["cross_validation_mdape"]["with_user_mistakes"], 2))
    for name in ("clean_inputs", "with_user_mistakes"):
        q = info["price_range"][f"ratio_quantiles_{name}"]
        print(f"80% range for {name}: prediction x {q['q10']:.3f} to prediction x {q['q90']:.3f}")


if __name__ == "__main__":
    main()

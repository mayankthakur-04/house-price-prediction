import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data.make_dataset import build_dataset, split_data
from src.features.preprocessing import build_preprocessor
from src.models.baselines import LocalityMedianBaseline
from src.models.metrics import report

X, y = build_dataset()
X_train, X_test, y_train, y_test = split_data(X, y)   # X_test and y_test are NOT used here

price_bins = pd.qcut(y_train, q=10, labels=False, duplicates="drop")
folds = list(
    StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    .split(X_train, price_bins)
)


def with_log_target(model):
    """Preprocess, train on log(1 + price), convert predictions back with expm1."""
    pipe = Pipeline([
        ("preprocess", build_preprocessor(X_train)),
        ("model", model),
    ])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


models = {
    "B1 global mean": DummyRegressor(strategy="mean"),
    "B2 median per neighborhood": LocalityMedianBaseline(),
    "Ridge (log target)": with_log_target(Ridge(alpha=10)),
}

results = {}
for name, model in models.items():
    oof_pred = cross_val_predict(model, X_train, y_train, cv=folds)
    results[name] = report(y_train, oof_pred)

print(pd.DataFrame(results).T.round(2).to_string())
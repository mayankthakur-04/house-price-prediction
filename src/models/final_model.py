import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.features.preprocessing import build_preprocessor

RIDGE_ALPHA = 3

# Best settings from the random search in scripts/tune_models.py
GB_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.08,
    max_depth=3,
    min_samples_leaf=3,
    subsample=0.6,
    max_features=1.0,
)


def _pipe(X_train, model):
    """Preprocessing pipeline followed by one model."""
    return Pipeline([
        ("preprocess", build_preprocessor(X_train)),
        ("model", model),
    ])


def _log_target(estimator):
    """Train on log(1 + price). Predictions are converted back with expm1."""
    return TransformedTargetRegressor(regressor=estimator, func=np.log1p, inverse_func=np.expm1)


def build_ridge_model(X_train):
    """Simple option: Ridge on the log of the price."""
    return _log_target(_pipe(X_train, Ridge(alpha=RIDGE_ALPHA)))


def build_final_model(X_train):
    """Blend: the average (on the log scale) of Ridge and Gradient Boosting."""
    blend = VotingRegressor([
        ("ridge", _pipe(X_train, Ridge(alpha=RIDGE_ALPHA))),
        ("gb", _pipe(X_train, GradientBoostingRegressor(**GB_PARAMS, random_state=RANDOM_STATE))),
    ])
    return _log_target(blend)

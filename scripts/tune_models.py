import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE
from src.data.make_dataset import build_dataset, split_data
from src.features.preprocessing import build_preprocessor
from src.models.metrics import mdape


def with_log_target(model):
    """Preprocess, train on log(1 + price), convert predictions back with expm1."""
    pipe = Pipeline([
        ("preprocess", build_preprocessor(X_train)),
        ("model", model),
    ])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def show(search, top=8):
    """Print the best settings. Score = MdAPE averaged over the folds."""
    results = pd.DataFrame(search.cv_results_)
    results["MdAPE"] = -results["mean_test_score"]   # the scorer is negated, so flip the sign
    results["std"] = results["std_test_score"]
    best = results[["params", "MdAPE", "std"]].sort_values("MdAPE").head(top)
    print(best.round(3).to_string(index=False))


X, y = build_dataset()
X_train, X_test, y_train, y_test = split_data(X, y)   # X_test and y_test are NOT used here

price_bins = pd.qcut(y_train, q=10, labels=False, duplicates="drop")
folds = list(
    StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    .split(X_train, price_bins)
)

# scikit-learn tries to maximize a score, so MdAPE is negated
scorer = make_scorer(mdape, greater_is_better=False)

# ---------------------------------------------------------------------------
# Ridge: how strong should the penalty be?
# ---------------------------------------------------------------------------
ridge_search = GridSearchCV(
    with_log_target(Ridge()),
    param_grid={"regressor__model__alpha": [0.1, 0.3, 1, 3, 10, 30, 100]},
    scoring=scorer,
    cv=folds,
    refit=False,
)
ridge_search.fit(X_train, y_train)
print("Ridge: MdAPE by alpha (fold average; alpha=10 was our first choice, about 5.04)")
show(ridge_search, top=7)

# ---------------------------------------------------------------------------
# Gradient Boosting: random search (this takes about 10 to 15 minutes)
# ---------------------------------------------------------------------------
gb_search = RandomizedSearchCV(
    with_log_target(GradientBoostingRegressor(random_state=RANDOM_STATE)),
    param_distributions={
        "regressor__model__n_estimators": [200, 400, 600],
        "regressor__model__learning_rate": [0.02, 0.03, 0.05, 0.08],
        "regressor__model__max_depth": [2, 3, 4],
        "regressor__model__min_samples_leaf": [3, 5, 10],
        "regressor__model__subsample": [0.6, 0.8, 1.0],
        "regressor__model__max_features": [0.3, 0.5, 1.0],
    },
    n_iter=25,
    scoring=scorer,
    cv=folds,
    refit=False,
    random_state=RANDOM_STATE,
)
gb_search.fit(X_train, y_train)
print("\nGradient Boosting: best 8 of 25 random settings (our first version had about 5.40)")
show(gb_search, top=8)

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer
from sklearn.model_selection import StratifiedKFold

from src.config import RANDOM_STATE
from src.data.make_dataset import build_dataset, split_data
from src.models.final_model import build_final_model
from src.models.metrics import mdape

X, y = build_dataset()
X_train, X_test, y_train, y_test = split_data(X, y)   # the test set is NOT used here

price_bins = pd.qcut(y_train, q=10, labels=False, duplicates="drop")
folds = list(
    StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    .split(X_train, price_bins)
)

# Higher score = better for scikit-learn, so MdAPE is negated.
# importance = score before shuffling - score after shuffling = increase in MdAPE
scorer = make_scorer(mdape, greater_is_better=False)

rows = []
for i, (fit_idx, val_idx) in enumerate(folds, 1):
    model = build_final_model(X_train)
    model.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])

    # Shuffle one original column at a time on houses the model has not seen
    result = permutation_importance(
        model,
        X_train.iloc[val_idx],
        y_train.iloc[val_idx],
        scoring=scorer,
        n_repeats=5,
        random_state=RANDOM_STATE,
    )
    rows.append(result.importances_mean)
    print(f"Fold {i} of {len(folds)} done")

importance = pd.DataFrame(rows, columns=X_train.columns)
summary = pd.DataFrame({
    "MdAPE_increase": importance.mean(),
    "std_over_folds": importance.std(),
}).sort_values("MdAPE_increase", ascending=False)

print("\nTop 15 features: how much the MdAPE (in points) grows when the column is shuffled")
print(summary.head(15).round(3).to_string())

print("\nFeatures whose shuffling changes the MdAPE by less than 0.02 points:")
print(", ".join(summary[summary["MdAPE_increase"] < 0.02].index))

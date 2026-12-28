"""What happens when users make mistakes in the web form?

The model of each form is trained on the clean training data. In the validation houses
we then add mistakes to the inputs, one group at a time and all together, and measure how
much the error grows. The sizes of the mistakes are ASSUMPTIONS (see src/models/noise.py),
so the result shows which inputs are most sensitive, not the exact error of real users.
Only the training set is used.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import RANDOM_STATE
from src.data.make_dataset import build_dataset, split_data
from src.models.final_model import build_final_model
from src.models.forms import FORMS, build_form_frame
from src.models.metrics import report
from src.models.noise import add_noise

CHECKED_FORMS = ["10 inputs, total finished basement", "14 inputs, total finished basement"]
SCENARIOS = {
    "clean inputs": [],
    "rating mistakes": ["ratings"],
    "area mistakes": ["areas"],
    "year mistakes": ["years"],
    "count mistakes": ["counts"],
    "all mistakes together": ["ratings", "areas", "years", "counts"],
}

X, y = build_dataset()
X_train, X_test, y_train, y_test = split_data(X, y)   # the test set is NOT used here

price_bins = pd.qcut(y_train, q=10, labels=False, duplicates="drop")
folds = list(
    StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    .split(X_train, price_bins)
)
true = y_train.to_numpy(dtype=float)

for form_name in CHECKED_FORMS:
    X_form = build_form_frame(X_train, FORMS[form_name])
    preds = {scenario: np.zeros(len(true)) for scenario in SCENARIOS}

    for fold_number, (fit_idx, val_idx) in enumerate(folds):
        model = build_final_model(X_form)
        model.fit(X_form.iloc[fit_idx], y_train.iloc[fit_idx])
        X_val = X_form.iloc[val_idx]
        for scenario, groups in SCENARIOS.items():
            rng = np.random.default_rng(RANDOM_STATE + fold_number)
            preds[scenario][val_idx] = model.predict(add_noise(X_val, groups, rng))
    print(f"{form_name} done")

    table = pd.DataFrame({s: report(true, p) for s, p in preds.items()}).T
    table = table[["MdAPE", "Within10%", "MdAPE_High"]]
    table["MdAPE_cost"] = table["MdAPE"] - table.loc["clean inputs", "MdAPE"]
    print(f"\n{form_name} (5-fold out-of-fold, training set only):")
    print(table.round(2).to_string())
    print()

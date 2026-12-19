import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import PartialDependenceDisplay

from src.config import PROJECT_ROOT
from src.data.make_dataset import build_dataset, split_data
from src.models.final_model import build_final_model

X, y = build_dataset()
X_train, X_test, y_train, y_test = split_data(X, y)   # the test set is NOT used here

model = build_final_model(X_train)
model.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# 1. Partial dependence: how does the predicted price change with one feature,
#    when everything else is kept as it is in the data?
# ---------------------------------------------------------------------------
features = ["Gr Liv Area", "Overall Qual", "Year Built", "Total Bsmt SF", "Overall Cond", "Garage Cars"]
# scikit-learn does not allow integer columns in partial dependence plots,
# so we use a copy where these columns are floats (the model itself is unchanged)
X_pdp = X_train.copy()
X_pdp[features] = X_pdp[features].astype(float)

fig, axes = plt.subplots(2, 3, figsize=(14, 7))
PartialDependenceDisplay.from_estimator(
    model, X_pdp, features, kind="average", grid_resolution=25, ax=axes.ravel(),
)
fig.suptitle("Predicted price (US dollars) when one feature changes")
fig.tight_layout()

figure_dir = PROJECT_ROOT / "docs" / "figures"
figure_dir.mkdir(parents=True, exist_ok=True)
figure_path = figure_dir / "partial_dependence.png"
fig.savefig(figure_path, dpi=150)
print("Saved plot:", figure_path)

# ---------------------------------------------------------------------------
# 2. Ridge part of the blend: direction of each effect
#    Ridge is trained on log(1 + price) and the number columns are standardized,
#    so exp(coefficient) - 1 is the % change of the price for +1 standard deviation.
# ---------------------------------------------------------------------------
ridge_pipe = model.regressor_.named_estimators_["ridge"]
names = ridge_pipe.named_steps["preprocess"].get_feature_names_out()
coefs = pd.Series(ridge_pipe.named_steps["model"].coef_, index=names)

numeric = coefs[coefs.index.str.startswith("num__")]
effect = ((np.exp(numeric) - 1) * 100).rename("price_change_pct_per_1_std")
effect.index = effect.index.str.replace("num__", "", regex=False)
effect = effect.reindex(effect.abs().sort_values(ascending=False).index)

print("\nRidge: change of the price in % for +1 standard deviation of the feature (number columns)")
print(effect.head(12).round(2).to_string())
print("\nOverall Cond:", round(effect["Overall Cond"], 2), "% per +1 standard deviation")

quality = coefs[coefs.index.str.startswith("ord__")]
quality_effect = ((np.exp(quality) - 1) * 100).rename("price_change_pct_per_rating_step")
quality_effect.index = quality_effect.index.str.replace("ord__", "", regex=False)
print("\nRidge: quality rating columns, change of the price in % per step "
      "(NA < Po < Fa < TA < Gd < Ex)")
print(quality_effect.sort_values(ascending=False).round(2).to_string())

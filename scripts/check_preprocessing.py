import numpy as np

from src.data.make_dataset import build_dataset, split_data
from src.features.preprocessing import build_preprocessor

X, y = build_dataset()
X_train, X_test, y_train, y_test = split_data(X, y)

pre = build_preprocessor(X_train)
Xt_train = pre.fit_transform(X_train)   # learn from training data only
Xt_test = pre.transform(X_test)         # only apply to test data

print("Train:", Xt_train.shape, "Test:", Xt_test.shape)
print("Missing values left, train:", int(np.isnan(Xt_train).sum()),
      "test:", int(np.isnan(Xt_test).sum()))
print("Number of output features:", len(pre.get_feature_names_out()))

# 1. Were the medians learned from train only?
imputer = pre.named_steps["lot_frontage"]
print("Lot Frontage median, train:", imputer.overall_median_,
      "| all data:", X["Lot Frontage"].median())

# 2. What happens with a neighborhood the model has never seen?
sample = X_test.iloc[[0]].copy()
sample["Neighborhood"] = "SomewhereNew"
print("Unseen neighborhood works, output shape:", pre.transform(sample).shape)

# 3. Rows with small gaps (decide in the review whether median/mode is fine)
gap_cols = ["Bsmt Qual", "Bsmt Cond", "Total Bsmt SF", "BsmtFin SF 1",
            "Bsmt Unf SF", "Bsmt Full Bath", "Garage Cars"]
print(X[X[gap_cols].isna().any(axis=1)][gap_cols])
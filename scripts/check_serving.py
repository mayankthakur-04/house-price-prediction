import joblib
import numpy as np

from src.config import MODELS_DIR
from src.data.clean import prepare_features
from src.data.load_data import load_raw_data
from src.data.make_dataset import build_dataset, split_data
from src.features.preprocessing import build_preprocessor

X, y = build_dataset()
X_train, X_test, y_train, y_test = split_data(X, y)

pre = build_preprocessor(X_train)
pre.fit(X_train)

# 1. Save and load
path = MODELS_DIR / "preprocessor.joblib"
joblib.dump(pre, path)
loaded = joblib.load(path)
same = np.allclose(pre.transform(X_test), loaded.transform(X_test))
print("Saved and loaded pipeline gives the same output:", same)

# 2. One raw house at a time, like the API will do
raw = load_raw_data()
one_house = raw.drop(columns="SalePrice").iloc[[0]]
out = loaded.transform(prepare_features(one_house))
print("Single request output shape:", out.shape)

# 3. Rare neighborhood groups
names = loaded.get_feature_names_out()
print("Infrequent groups:", [n for n in names if "infrequent" in n])

# 4. Medians learned from train only: how many neighborhoods differ from the all-data medians?
imputer = loaded.named_steps["lot_frontage"]
all_medians = X.groupby("Neighborhood")["Lot Frontage"].median()
changed = int(((imputer.neighborhood_medians_ - all_medians).abs() > 0).sum())
print("Neighborhood medians that differ, train vs all data:", changed)
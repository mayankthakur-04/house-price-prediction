"""Is the saved model really the model that the code builds?

Trains the same model again in memory and compares its predictions with the saved
model on training houses. The test set is NOT used.
"""
import json

import joblib
import numpy as np
import sklearn

from src.data.make_dataset import build_dataset, split_data
from src.models.final_model import build_final_model
from src.models.forms import FORMS, build_form_frame
from src.models.train import FORM_NAME, INFO_FILE, MODEL_FILE, RANGES_FILE

info = json.loads(INFO_FILE.read_text())
ranges = json.loads(RANGES_FILE.read_text())
saved_model = joblib.load(MODEL_FILE)

columns = FORMS[FORM_NAME]
X, y = build_dataset()
X_train, X_test, y_train, y_test = split_data(X, y)    # the test set is NOT used here
X_form = build_form_frame(X_train, columns)

fresh_model = build_final_model(X_form)
fresh_model.fit(X_form, y_train)

sample = X_form.iloc[:200]
same = np.allclose(saved_model.predict(sample), fresh_model.predict(sample))
print("Saved model and a freshly trained model give the same predictions:", same)
print("Input columns in the info file match the code:", info["input_columns"] == columns)
print("Every input has a range or a list in feature_ranges.json:", set(ranges) == set(columns))
print("scikit-learn version, saved:", info["versions"]["scikit_learn"], "| now:", sklearn.__version__)

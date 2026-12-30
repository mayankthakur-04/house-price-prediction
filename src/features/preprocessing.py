import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Quality rating columns. The order comes from the meaning of the ratings.
QUALITY_COLUMNS = [
    "Exter Qual", "Exter Cond", "Bsmt Qual", "Bsmt Cond", "Heating QC",
    "Kitchen Qual", "Fireplace Qu", "Garage Qual", "Garage Cond", "Pool QC",
]
QUALITY_ORDER = ["NA", "Po", "Fa", "TA", "Gd", "Ex"]

# Categories with fewer houses than this are grouped as "infrequent"
MIN_CATEGORY_COUNT = 10


class LotFrontageImputer(TransformerMixin, BaseEstimator):
    """Fill missing Lot Frontage with the median of the same Neighborhood.

    The medians are learned from the training data only.
    """

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.overall_median_ = X["Lot Frontage"].median()
        self.neighborhood_medians_ = X.groupby("Neighborhood")["Lot Frontage"].median()
        return self

    def transform(self, X):
        X = X.copy()
        fill_values = (
            X["Neighborhood"].map(self.neighborhood_medians_).fillna(self.overall_median_)
        )
        X["Lot Frontage"] = X["Lot Frontage"].fillna(fill_values)
        return X

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return self.feature_names_in_
        return np.asarray(input_features, dtype=object)


def build_preprocessor(X: pd.DataFrame) -> Pipeline:
    """Build the preprocessing pipeline. Column groups are read from X.

    X can be the full table or a smaller table with only some of the columns.
    Parts that need a missing column are left out.
    """
    quality_cols = [c for c in QUALITY_COLUMNS if c in X.columns]
    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    nominal_cols = [
        c for c in X.columns if c not in numeric_cols and c not in quality_cols
    ]

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    ordinal_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(
            categories=[QUALITY_ORDER] * len(quality_cols),
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])

    nominal_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=MIN_CATEGORY_COUNT,
            sparse_output=False,
        )),
    ])

    groups = []
    if numeric_cols:
        groups.append(("num", numeric_pipe, numeric_cols))
    if quality_cols:
        groups.append(("ord", ordinal_pipe, quality_cols))
    if nominal_cols:
        groups.append(("nom", nominal_pipe, nominal_cols))
    columns = ColumnTransformer(groups, remainder="drop")

    steps = []
    if {"Lot Frontage", "Neighborhood"} <= set(X.columns):
        steps.append(("lot_frontage", LotFrontageImputer()))
    steps.append(("columns", columns))
    return Pipeline(steps)
import numpy as np
import pandas as pd

KEEP_SALE_CONDITIONS = ["Normal", "Partial"]
LARGE_AREA_LIMIT = 4000

COLUMNS_TO_DROP = [
    "Order", "PID",                                  # row identifiers
    "Sale Type", "Sale Condition",                   # not known before the sale
    "1st Flr SF", "2nd Flr SF", "Low Qual Fin SF",   # repeat Gr Liv Area
    "Yr Sold", "Mo Sold",                            # not inputs for a price today
    "Garage Yr Blt", "Garage Area",                  # see docs/eda_decisions.md
]


def filter_training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only normal market sales. Used to build training data only,
    never for new prediction requests."""
    df = df[df["Sale Condition"].isin(KEEP_SALE_CONDITIONS)]
    is_large_partial = (df["Sale Condition"] == "Partial") & (df["Gr Liv Area"] > LARGE_AREA_LIMIT)
    return df[~is_large_partial].reset_index(drop=True)


def prepare_features(X: pd.DataFrame) -> pd.DataFrame:
    """Rule-based feature preparation. Used in training and in the API."""
    X = X.copy()

    # A garage type is given, but quality or condition says "NA": treat as missing
    has_garage = X["Garage Type"] != "NA"
    for col in ["Garage Qual", "Garage Cond"]:
        X.loc[has_garage & (X[col] == "NA"), col] = np.nan

    # No basement: all basement numbers must be 0
    basement_number_cols = [
        "BsmtFin SF 1", "BsmtFin SF 2", "Bsmt Unf SF",
        "Total Bsmt SF", "Bsmt Full Bath", "Bsmt Half Bath",
    ]
    no_basement = X["Bsmt Qual"] == "NA"
    X.loc[no_basement, basement_number_cols] = (
        X.loc[no_basement, basement_number_cols].fillna(0)
    )

    # New feature: does the house have more than one floor?
    X["has_second_floor"] = (X["2nd Flr SF"] > 0).astype(int)

    # MS SubClass is a category code, not a number
    X["MS SubClass"] = X["MS SubClass"].astype(str)

    return X.drop(columns=COLUMNS_TO_DROP, errors="ignore")
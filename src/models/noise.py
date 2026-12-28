"""Simulate the mistakes that users make when they fill in the web form.

The sizes of the mistakes below are ASSUMPTIONS, not measurements.
"""
import numpy as np

KITCHEN_ORDER = ["Po", "Fa", "TA", "Gd", "Ex"]

RATING_COLUMNS = ["Overall Qual", "Overall Cond"]          # scale 1 to 10
AREA_COLUMNS = ["Gr Liv Area", "Total Bsmt SF", "Bsmt Fin SF", "BsmtFin SF 1", "Lot Area"]
COUNT_COLUMNS = ["Garage Cars", "Full Bath", "Half Bath", "Bedroom AbvGr"]

RATING_WRONG_SHARE = 0.40   # 40% of the users are one step away from the assessor rating
AREA_ERROR = 0.10           # areas are off by about 10% (log scale standard deviation)
YEAR_BUILT_ERROR = 3        # standard deviation in years
YEAR_REMOD_ERROR = 5        # standard deviation in years
COUNT_WRONG_SHARE = 0.10    # 10% of the users are off by one


def _steps(rng, n, wrong_share):
    """-1, 0 or +1 for every house. The share of non-zero steps is wrong_share."""
    half = wrong_share / 2
    return rng.choice([-1, 0, 1], size=n, p=[half, 1 - wrong_share, half])


def add_noise(X, groups, rng):
    """Return a copy of X where the chosen groups of inputs contain user mistakes.

    groups can contain: "ratings", "areas", "years", "counts".
    """
    X = X.copy()
    n = len(X)

    if "ratings" in groups:
        for col in RATING_COLUMNS:
            if col in X.columns:
                X[col] = (X[col] + _steps(rng, n, RATING_WRONG_SHARE)).clip(1, 10)
        if "Kitchen Qual" in X.columns:
            position = X["Kitchen Qual"].map({c: i for i, c in enumerate(KITCHEN_ORDER)})
            position = (position + _steps(rng, n, RATING_WRONG_SHARE)).clip(0, len(KITCHEN_ORDER) - 1)
            X["Kitchen Qual"] = position.astype(int).map(dict(enumerate(KITCHEN_ORDER)))

    if "areas" in groups:
        for col in AREA_COLUMNS:
            if col in X.columns:
                X[col] = X[col] * np.exp(rng.normal(0, AREA_ERROR, n))

    if "years" in groups:
        if "Year Built" in X.columns:
            X["Year Built"] = X["Year Built"] + np.round(rng.normal(0, YEAR_BUILT_ERROR, n))
        if "Year Remod/Add" in X.columns:
            remodel = X["Year Remod/Add"] + np.round(rng.normal(0, YEAR_REMOD_ERROR, n))
            built = X["Year Built"] if "Year Built" in X.columns else remodel
            X["Year Remod/Add"] = np.maximum(remodel, built)   # a remodel is never before the build

    if "counts" in groups:
        for col in COUNT_COLUMNS:
            if col in X.columns:
                X[col] = (X[col] + _steps(rng, n, COUNT_WRONG_SHARE)).clip(lower=0)

    return X

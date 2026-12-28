"""Input columns for the web form.

"Bsmt Fin SF" is the TOTAL finished basement area (BsmtFin SF 1 + BsmtFin SF 2).
A user can answer it easily, while "BsmtFin SF 1" is only the first finished part.
"""

FORM_8 = [
    "Gr Liv Area", "Overall Qual", "Year Built", "Total Bsmt SF",
    "Overall Cond", "Neighborhood", "Garage Cars", "Lot Area",
]
FORM_10 = FORM_8 + ["BsmtFin SF 1", "Year Remod/Add"]
FORM_14 = FORM_10 + ["Full Bath", "Half Bath", "Bedroom AbvGr", "Kitchen Qual"]


def with_total_finished(columns):
    """Replace BsmtFin SF 1 by the total finished basement area."""
    return ["Bsmt Fin SF" if col == "BsmtFin SF 1" else col for col in columns]


FORMS = {
    "10 inputs, BsmtFin SF 1": FORM_10,
    "10 inputs, total finished basement": with_total_finished(FORM_10),
    "14 inputs, BsmtFin SF 1": FORM_14,
    "14 inputs, total finished basement": with_total_finished(FORM_14),
}


def build_form_frame(X, columns):
    """Select the form columns. Adds "Bsmt Fin SF" when the form asks for it.

    In the training data it is BsmtFin SF 1 + BsmtFin SF 2. In the web form the user
    enters it directly.
    """
    X = X.copy()
    if "Bsmt Fin SF" in columns:
        X["Bsmt Fin SF"] = X[["BsmtFin SF 1", "BsmtFin SF 2"]].sum(axis=1, min_count=1)
    return X[columns]

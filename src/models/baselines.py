import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class LocalityMedianBaseline(RegressorMixin, BaseEstimator):
    """B2: predict the median price of the house's Neighborhood."""

    def fit(self, X, y):
        prices = pd.Series(np.asarray(y, dtype=float), index=X.index)
        self.medians_ = prices.groupby(X["Neighborhood"]).median()
        self.overall_median_ = float(prices.median())
        return self

    def predict(self, X):
        filled = X["Neighborhood"].map(self.medians_).fillna(self.overall_median_)
        return filled.to_numpy()
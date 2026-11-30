import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, TARGET, TEST_SIZE
from src.data.clean import filter_training_rows, prepare_features
from src.data.load_data import load_raw_data


def build_dataset():
    """Return X (features) and y (SalePrice, original scale)."""
    df = load_raw_data()
    df = filter_training_rows(df)
    y = df[TARGET]
    X = prepare_features(df.drop(columns=TARGET))
    return X, y


def split_data(X, y):
    """Train/test split. Stratified by price decile so that expensive houses
    appear in both parts in the same share."""
    price_bins = pd.qcut(y, q=10, labels=False, duplicates="drop")
    return train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=price_bins,
    )
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "return_status"
ID_COLUMN = "order_id"
RAW_FEATURE_COLUMNS = [
    ID_COLUMN,
    "product_category",
    "original_price_inr",
    "discount_amount_inr",
    "paid_price_inr",
    "promised_delivery_days",
    "actual_delivery_days",
    "historical_customer_rating",
    "previous_orders",
    "previous_returns",
    "payment_method",
]
NUMERIC_FEATURES = [
    "original_price_inr",
    "discount_amount_inr",
    "paid_price_inr",
    "promised_delivery_days",
    "actual_delivery_days",
    "historical_customer_rating",
    "previous_orders",
    "previous_returns",
    "discount_percentage",
    "delivery_delay_days",
    "customer_return_frequency",
]
CATEGORICAL_FEATURES = ["product_category", "payment_method"]


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Clean raw order features and add business-derived predictors."""
    missing_columns = set(RAW_FEATURE_COLUMNS) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required feature columns: {sorted(missing_columns)}")

    features = data.drop(columns=[ID_COLUMN], errors="ignore").copy()
    numeric_columns = [column for column in RAW_FEATURE_COLUMNS if column in NUMERIC_FEATURES]
    for column in numeric_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    features.loc[features["original_price_inr"] <= 0, "original_price_inr"] = np.nan
    invalid_discount = (
        (features["discount_amount_inr"] < 0)
        | (features["discount_amount_inr"] > features["original_price_inr"])
    )
    features.loc[invalid_discount, "discount_amount_inr"] = np.nan
    features.loc[features["paid_price_inr"] < 0, "paid_price_inr"] = np.nan
    features.loc[features["promised_delivery_days"] <= 0, "promised_delivery_days"] = np.nan
    features.loc[features["actual_delivery_days"] < 0, "actual_delivery_days"] = np.nan
    invalid_rating = ~features["historical_customer_rating"].between(1, 5)
    features.loc[invalid_rating, "historical_customer_rating"] = np.nan
    features.loc[features["previous_orders"] <= 0, "previous_orders"] = np.nan
    invalid_returns = (
        (features["previous_returns"] < 0)
        | (features["previous_returns"] > features["previous_orders"])
    )
    features.loc[invalid_returns, "previous_returns"] = np.nan

    features["discount_percentage"] = (
        features["discount_amount_inr"] / features["original_price_inr"] * 100
    )
    features["delivery_delay_days"] = (
        features["actual_delivery_days"] - features["promised_delivery_days"]
    )
    features["customer_return_frequency"] = (
        features["previous_returns"] / features["previous_orders"]
    )
    return features[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
import numpy as np
import pandas as pd

from src.preprocess import build_preprocessor, prepare_features


def sample_orders() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": ["A", "B", "C"],
            "product_category": ["Home", None, "Electronics"],
            "original_price_inr": [100.0, 200.0, 300.0],
            "discount_amount_inr": [20.0, 25.0, 301.0],
            "paid_price_inr": [80.0, 175.0, 0.0],
            "promised_delivery_days": [3, 5, 0],
            "actual_delivery_days": [5, -1, 8],
            "historical_customer_rating": [4.0, 8.0, 2.0],
            "previous_orders": [4, 0, 10],
            "previous_returns": [2, 0, 12],
            "payment_method": ["Card", "UPI", "COD"],
        }
    )


def test_feature_engineering_cleans_invalid_values_and_imputes() -> None:
    features = prepare_features(sample_orders())

    assert features.loc[0, "discount_percentage"] == 20.0
    assert features.loc[0, "delivery_delay_days"] == 2
    assert features.loc[0, "customer_return_frequency"] == 0.5
    assert np.isnan(features.loc[1, "historical_customer_rating"])
    assert np.isnan(features.loc[2, "discount_amount_inr"])
    assert "order_id" not in features

    transformed = build_preprocessor().fit_transform(features)
    dense = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    assert transformed.shape[0] == len(features)
    assert np.isfinite(dense).all()
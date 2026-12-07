from pathlib import Path

from sklearn.linear_model import LogisticRegression

from src.train import build_model_pipeline, load_training_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_training_loads_data_and_produces_predictions() -> None:
    features, target = load_training_data(PROJECT_ROOT / "data" / "ecommerce_returns.csv")
    model = build_model_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    )
    model.fit(features.iloc[:1200], target.iloc[:1200])
    predictions = model.predict(features.iloc[1200:])

    assert len(features) == 1500
    assert set(predictions).issubset({0, 1})
    assert len(predictions) == 300
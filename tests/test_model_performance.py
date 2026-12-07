from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.evaluate import calculate_metrics
from src.train import build_model_pipeline, load_training_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MINIMUM_ACCURACY = 0.65
MINIMUM_WEIGHTED_F1 = 0.65


def test_stratified_holdout_meets_quality_gate() -> None:
    features, target = load_training_data(PROJECT_ROOT / "data" / "ecommerce_returns.csv")
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )
    model = build_model_pipeline(
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42)
    )
    model.fit(x_train, y_train)
    metrics = calculate_metrics(y_test, model.predict(x_test))

    assert metrics["accuracy"] >= MINIMUM_ACCURACY, metrics
    assert metrics["f1_weighted"] >= MINIMUM_WEIGHTED_F1, metrics
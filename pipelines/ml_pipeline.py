from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from prefect import flow, get_run_logger, task
from sklearn.model_selection import train_test_split

from src.evaluate import calculate_metrics
from src.preprocess import TARGET_COLUMN, prepare_features
from src.train import LABELS, PROJECT_ROOT, run_training


@task(retries=1, retry_delay_seconds=1, name="load-data")
def load_data(data_path: str) -> str:
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    data = pd.read_csv(path)
    if TARGET_COLUMN not in data:
        raise ValueError(f"Expected target column {TARGET_COLUMN!r}")
    get_run_logger().info("Loaded %s rows and %s columns from %s", *data.shape, path)
    return str(path)


@task(retries=1, retry_delay_seconds=1, name="preprocess-features")
def preprocess_data(data_path: str) -> dict:
    data = pd.read_csv(data_path)
    features = prepare_features(data.drop(columns=[TARGET_COLUMN]))
    summary = {
        "rows": len(features),
        "feature_count": features.shape[1],
        "missing_cells_before_pipeline_imputation": int(features.isna().sum().sum()),
    }
    get_run_logger().info("Prepared engineered feature matrix: %s", summary)
    return summary


@task(retries=1, retry_delay_seconds=1, name="train-and-track-models")
def train_models(data_path: str) -> str:
    result = run_training(Path(data_path), PROJECT_ROOT)
    get_run_logger().info("Training selected %s", result["winner"])
    return str(PROJECT_ROOT / "models" / "best_model.joblib")


@task(retries=1, retry_delay_seconds=1, name="evaluate-best-model")
def evaluate_model(data_path: str, model_path: str) -> dict:
    data = pd.read_csv(data_path)
    target = data[TARGET_COLUMN].map(LABELS).astype(int)
    _, x_test, _, y_test = train_test_split(
        data.drop(columns=[TARGET_COLUMN]),
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )
    fitted_model = joblib.load(model_path)
    metrics = calculate_metrics(y_test, fitted_model.predict(x_test))
    output = PROJECT_ROOT / "evidence" / "pipeline_evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(pd.Series(metrics).to_json(indent=2) + "\n", encoding="utf-8")
    get_run_logger().info("Final evaluation metrics: %s", metrics)
    return metrics


@flow(name="set-4-product-return-ml-pipeline", log_prints=True)
def product_return_pipeline(
    data_path: str = str(PROJECT_ROOT / "data" / "ecommerce_returns.csv"),
) -> dict:
    resolved_path = load_data(data_path)
    preprocess_data(resolved_path)
    model_path = train_models(resolved_path)
    return evaluate_model(resolved_path, model_path)


if __name__ == "__main__":
    product_return_pipeline()
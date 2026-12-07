from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.evaluate import calculate_metrics, save_confusion_matrix
from src.preprocess import (
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_preprocessor,
    prepare_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_REGISTRY_NAME = "ProductReturnClassifier"
LABELS = {"Not Returned": 0, "Returned": 1}


def load_training_data(data_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(data_path)
    required = set(RAW_FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if data[TARGET_COLUMN].isna().any():
        raise ValueError(f"Target column {TARGET_COLUMN!r} contains missing values")
    target = data[TARGET_COLUMN].map(LABELS)
    if target.isna().any():
        unknown = sorted(data.loc[target.isna(), TARGET_COLUMN].astype(str).unique())
        raise ValueError(f"Unexpected target labels: {unknown}")
    return data[RAW_FEATURE_COLUMNS], target.astype(int)


def build_model_pipeline(classifier) -> Pipeline:
    return Pipeline(
        steps=[
            ("feature_engineering", FunctionTransformer(prepare_features, validate=False)),
            ("preprocess", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def configure_mlflow(project_root: Path = PROJECT_ROOT) -> None:
    tracking_db = (project_root / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db}")
    experiment_name = "Ecommerce Product Returns - Set 4"
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(
            experiment_name,
            artifact_location=(project_root / "mlruns").as_uri(),
        )
    mlflow.set_experiment(experiment_name)


def _log_run(name, pipeline, cv_f1, metrics, best_params, y_test, predictions, evidence_dir):
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_param("model", name)
        mlflow.log_param("selection_metric", "5-fold stratified CV weighted F1")
        mlflow.log_metric("cv_f1_weighted", float(cv_f1))
        mlflow.log_params({key: str(value) for key, value in best_params.items()})
        mlflow.log_metrics(metrics)
        matrix_path = evidence_dir / f"confusion_matrix_{name}.png"
        save_confusion_matrix(y_test, predictions, matrix_path, f"{name} Test Confusion Matrix")
        mlflow.log_artifact(str(matrix_path), artifact_path="confusion_matrices")
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            serialization_format="cloudpickle",
        )
        return run.info.run_id


def run_training(
    data_path: Path,
    project_root: Path = PROJECT_ROOT,
    tune: bool = True,
    log_experiments: bool = True,
) -> dict:
    evidence_dir = project_root / "evidence"
    model_dir = project_root / "models"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    if log_experiments:
        configure_mlflow(project_root)

    features, target = load_training_data(data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = [
        (
            "logistic_regression",
            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42),
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                max_features="sqrt",
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
    fitted_runs = []
    for name, classifier in candidates:
        pipeline = build_model_pipeline(classifier)
        cv_f1 = cross_val_score(
            pipeline, x_train, y_train, cv=cv, scoring="f1_weighted", n_jobs=1
        ).mean()
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        metrics = calculate_metrics(y_test, predictions)
        matrix = confusion_matrix(y_test, predictions, labels=[0, 1]).tolist()
        params = pipeline.named_steps["classifier"].get_params(deep=False)
        run_id = (
            _log_run(name, pipeline, cv_f1, metrics, params, y_test, predictions, evidence_dir)
            if log_experiments
            else None
        )
        fitted_runs.append(
            {"name": name, "pipeline": pipeline, "cv_f1_weighted": float(cv_f1),
               "metrics": metrics, "confusion_matrix": matrix, "run_id": run_id}
        )

    gradient_pipeline = build_model_pipeline(GradientBoostingClassifier(random_state=42))
    grid = GridSearchCV(
        gradient_pipeline,
        param_grid={
            "classifier__n_estimators": [100, 200],
            "classifier__learning_rate": [0.03, 0.07],
            "classifier__max_depth": [1, 2],
        },
        scoring="f1_weighted",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(x_train, y_train)
    tuned_pipeline = grid.best_estimator_
    tuned_predictions = tuned_pipeline.predict(x_test)
    tuned_metrics = calculate_metrics(y_test, tuned_predictions)
    tuned_matrix = confusion_matrix(y_test, tuned_predictions, labels=[0, 1]).tolist()
    tuned_params = {key: value for key, value in grid.best_params_.items()}
    tuned_run_id = (
        _log_run(
            "gradient_boosting_tuned",
            tuned_pipeline,
            grid.best_score_,
            tuned_metrics,
            tuned_params,
            y_test,
            tuned_predictions,
            evidence_dir,
        )
        if log_experiments
        else None
    )
    fitted_runs.append(
        {"name": "gradient_boosting_tuned", "pipeline": tuned_pipeline,
         "cv_f1_weighted": float(grid.best_score_), "metrics": tuned_metrics,
         "confusion_matrix": tuned_matrix, "run_id": tuned_run_id,
         "best_params": tuned_params}
    )

    winner = max(fitted_runs, key=lambda item: (item["cv_f1_weighted"], item["metrics"]["accuracy"]))
    model_path = model_dir / "best_model.joblib"
    joblib.dump(winner["pipeline"], model_path)
    results = [
        {
            "model": item["name"],
            "cv_f1_weighted": item["cv_f1_weighted"],
            **item["metrics"],
            "confusion_matrix": item["confusion_matrix"],
            "best_params": item.get("best_params", {}),
            "run_id": item["run_id"],
        }
        for item in fitted_runs
    ]
    result_payload = {
        "selection_rule": "Highest 5-fold stratified CV weighted F1; test data used for final reporting only.",
        "winner": winner["name"],
        "winner_test_metrics": winner["metrics"],
        "models": results,
    }
    (evidence_dir / "model_metrics.json").write_text(
        json.dumps(result_payload, indent=2) + "\n", encoding="utf-8"
    )
    if log_experiments:
        experiment = mlflow.get_experiment_by_name("Ecommerce Product Returns - Set 4")
        logged_runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="attributes.status = 'FINISHED'",
            order_by=["metrics.cv_f1_weighted DESC"],
        )
        table_rows = [
            "MLflow finished runs (sorted by 5-fold CV weighted F1)",
            "run_id | model | cv_f1 | accuracy | precision_weighted | recall_weighted | f1_weighted",
            "-" * 118,
        ]
        for _, run in logged_runs.iterrows():
            table_rows.append(
                f"{run['run_id']} | {run.get('params.model', 'unknown')} | "
                f"{run.get('metrics.cv_f1_weighted', float('nan')):.4f} | "
                f"{run.get('metrics.accuracy', float('nan')):.4f} | "
                f"{run.get('metrics.precision_weighted', float('nan')):.4f} | "
                f"{run.get('metrics.recall_weighted', float('nan')):.4f} | "
                f"{run.get('metrics.f1_weighted', float('nan')):.4f}"
            )
    else:
        table_rows = ["model | cv_f1 | accuracy | precision_weighted | recall_weighted | f1_weighted"]
        for item in sorted(results, key=lambda row: row["cv_f1_weighted"], reverse=True):
            table_rows.append(
                f"{item['model']} | {item['cv_f1_weighted']:.4f} | {item['accuracy']:.4f} | "
                f"{item['precision_weighted']:.4f} | {item['recall_weighted']:.4f} | "
                f"{item['f1_weighted']:.4f}"
            )
    table_rows.append(f"\nSelected by CV: {winner['name']}")
    table = "\n".join(table_rows) + "\n"
    (evidence_dir / "mlflow_comparison.txt").write_text(table, encoding="utf-8")
    print(table)

    if log_experiments:
        winner_run = next(item["run_id"] for item in fitted_runs if item["name"] == winner["name"])
        registered = mlflow.register_model(
            model_uri=f"runs:/{winner_run}/model",
            name=MODEL_REGISTRY_NAME,
            await_registration_for=30,
        )
        MlflowClient().set_registered_model_alias(
            MODEL_REGISTRY_NAME, "champion", str(registered.version)
        )
        result_payload["registered_model"] = {
            "name": MODEL_REGISTRY_NAME,
            "version": str(registered.version),
            "alias": "champion",
        }
        (evidence_dir / "model_metrics.json").write_text(
            json.dumps(result_payload, indent=2) + "\n", encoding="utf-8"
        )
    return result_payload


if __name__ == "__main__":
    result = run_training(PROJECT_ROOT / "data" / "ecommerce_returns.csv")
    print(f"\nWinner: {result['winner']} | test metrics: {result['winner_test_metrics']}")
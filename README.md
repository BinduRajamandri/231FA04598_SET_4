# E-Commerce Product Return Prediction

Set 4 assessment project for predicting `return_status` from the supplied ecommerce order data. The implementation uses a leakage-safe scikit-learn pipeline, MLflow tracking and registry, a local Prefect flow, FastAPI, Docker, and GitHub Actions.

## Dataset and Features

Training data is `data/ecommerce_returns.csv`; `raw_downloads/` contains the original Drive downloads and is excluded from Git. The target is `return_status` (`Not Returned` / `Returned`). The pipeline drops `order_id`, validates invalid prices, ratings, delivery days, and return counts, imputes missing values, scales numeric columns, and one-hot encodes categories. It creates `discount_percentage`, `delivery_delay_days`, and `customer_return_frequency` from fields present in the supplied data.

## Run Locally

Use Python 3.11 and install `requirements-dev.txt` in a virtual environment. From this directory:

```powershell
python -m src.eda
python -m src.train
python -m pipelines.ml_pipeline *> evidence/pipeline_run.log
python -m ruff check src tests app pipelines
python -m pytest -q
```

Training writes `models/best_model.joblib`, confusion matrix plots, metric JSON, the MLflow run comparison, and EDA artifacts. MLflow's SQLite backend is `mlflow.db`; model artifacts are under `mlruns/`. To inspect experiments, run:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Then open `http://127.0.0.1:5000`.

## API and Container

The API exposes `GET /health`, `POST /predict`, and Swagger UI at `/docs`. Its request schema matches the raw dataset input columns, with `order_id` accepted for traceability and excluded from model features.

```powershell
docker build -t mlops-api .
docker run -d -p 8000:8000 --name mlops-container mlops-api
Invoke-RestMethod http://localhost:8000/health
```

The GitHub Actions workflow runs Ruff and pytest, verifies the API import, builds the Docker image, and publishes it to GHCR on pushes to `main` using `GITHUB_TOKEN`.

## Assessment Evidence

The question paper and original downloads are in `raw_downloads/`. Generated analysis and execution results are in `evidence/`. `WHITE_PAPER_NOTES.md` contains the task procedures, commands, workflow diagram, and measured model results.
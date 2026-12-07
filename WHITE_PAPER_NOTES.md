# Set 4: E-Commerce Product Return Prediction

**Roll number:** 231FA004598  
**Assigned set:** 4  
**Target:** `return_status` (`Returned` / `Not Returned`)  
**Training file:** `data/ecommerce_returns.csv`  
**Question paper:** `raw_downloads/Section-2 Lab QP.docx`

## Task 1: Load, Inspect, and Preprocess

1. Read the CSV with pandas and confirm its schema before selecting features. It has 1,500 rows and 12 columns, including `order_id` and the target. There are 0 duplicate rows and 0 duplicate order IDs.
2. EDA recorded data types, descriptive statistics, missing values, outliers, and class distribution in `evidence/eda_summary.txt`. The target counts are 793 `Not Returned` and 707 `Returned`.
3. Missing values: 37 each in `product_category`, `original_price_inr`, `discount_amount_inr`, and `historical_customer_rating`. Invalid values include 4 negative actual delivery times and 4 non-missing ratings outside 1-5. The IQR check found 25 discount-amount and 27 previous-return outliers.
4. Drop the identifier `order_id` from model features. Convert invalid prices, discounts, ratings, delivery days, and impossible previous-return counts to missing values; impute numeric values with the training-fold median and categories with the mode.
5. Scale numeric values with `StandardScaler`; one-hot encode `product_category` and `payment_method` using `OneHotEncoder(handle_unknown="ignore")`. Keep these transforms inside a scikit-learn `Pipeline` so CV folds and the held-out set do not leak fitted preprocessing statistics.

## Task 2: Engineer Features, Train, and Evaluate

Create the three requested business features:

```python
discount_percentage = 100 * discount_amount_inr / original_price_inr
delivery_delay_days = actual_delivery_days - promised_delivery_days
customer_return_frequency = previous_returns / previous_orders
```

Use a stratified 80/20 split with `random_state=42` and five-fold shuffled `StratifiedKFold` CV on the training partition. Compare balanced Logistic Regression, balanced Random Forest, and a Gradient Boosting classifier tuned with `GridSearchCV` (`n_estimators` 100/200, `learning_rate` 0.03/0.07, `max_depth` 1/2). Select by cross-validation weighted F1; use the test set for final reporting, not model selection. Save the complete feature-engineering + imputation + scaling + encoding + classifier pipeline to `models/best_model.joblib`.

### Held-Out Results

Confusion matrices use row/column order `[Not Returned, Returned]` (actual rows, predicted columns).

| Model | CV weighted F1 | Accuracy | Weighted precision | Weighted recall | Weighted F1 | Confusion matrix |
|---|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.7177 | 0.6967 | 0.6966 | 0.6967 | 0.6966 | `[[114, 45], [46, 95]]` |
| Random Forest | 0.6934 | 0.6867 | 0.6862 | 0.6867 | 0.6859 | `[[116, 43], [51, 90]]` |
| Tuned Gradient Boosting | 0.7096 | 0.7100 | 0.7096 | 0.7100 | 0.7094 | `[[119, 40], [47, 94]]` |

The registered winner is Logistic Regression because it has the highest five-fold CV weighted F1 (0.7177). Gradient Boosting has the best single held-out accuracy, but choosing it after examining test results would bias the comparison. The assignment's suggested 0.85 level is not reached: repeated leakage-safe baselines and tuning remain around 0.69-0.71 on this dataset. The CI quality gate is set transparently at accuracy/F1 >= 0.65, which the deterministic holdout passes; it is not presented as 0.85 performance.

## Task 3: FastAPI Deployment

`app/main.py` exposes `GET /health`, `POST /predict`, and Swagger UI at `/docs`. The strict Pydantic request has exactly the 11 raw input columns (including `order_id` for logging; the pipeline drops it). `/predict` returns the class, both class probabilities, and latency. It logs the order ID, prediction, latency, and errors. The model is loaded from `models/best_model.joblib`.

Verified sample from `raw_downloads/unseen_orders.csv`:

```json
{
  "order_id": "ORD01501",
  "product_category": "Electronics",
  "original_price_inr": 4280.05,
  "discount_amount_inr": 978.95,
  "paid_price_inr": 3301.1,
  "promised_delivery_days": 4,
  "actual_delivery_days": 5,
  "historical_customer_rating": 1.76,
  "previous_orders": 20,
  "previous_returns": 3,
  "payment_method": "Card"
}
```

The test client received HTTP 200 from both endpoints. Prediction: `Not Returned`; probabilities: `Not Returned` 0.5161, `Returned` 0.4839. Full request and response are in `evidence/api_test_output.json`.

## Task 4: GitHub Repository and Container

The supplied remote is `https://github.com/BinduRajamandri/231FA04598_SET_4.git`. The local project folder follows the supplied roll number exactly: `231FA004598_Set4`. `Dockerfile` uses Python 3.11 slim, installs pinned API dependencies, copies the saved model, runs Uvicorn as non-root, and exposes port 8000. `.dockerignore` excludes data, raw downloads, test/tracking artifacts, and caches.

```powershell
docker build -t mlops-api .
docker run -d -p 8000:8000 --name mlops-container mlops-api
Invoke-RestMethod http://localhost:8000/health
```

Container build/run could not be completed locally because Docker Desktop's Linux engine is unavailable (`dockerDesktopLinuxEngine` named pipe is missing). The API/model behavior itself was verified in-process; see `evidence/docker_build.log` and `evidence/api_test_output.json`. GitHub Actions run #1 is also building the image on its hosted runner.

## Task 5: CI/CD with GitHub Actions

`.github/workflows/ci.yml` runs on pushes and pull requests to `main`. It installs `requirements-dev.txt`, runs Ruff and pytest, checks the FastAPI import, then builds a Docker image. On pushes it logs in to GHCR using the scoped `GITHUB_TOKEN` and publishes `ghcr.io/bindurajamandri/231fa04598_set_4:latest`. The image name is lowercased for GHCR compatibility.

```powershell
python -m ruff check src tests app pipelines
python -m pytest -q
python -c "from app.main import app; print(app.title)"
```

These local checks pass. Commit `c89f33d` was pushed to `main` on `https://github.com/BinduRajamandri/231FA04598_SET_4`. GitHub Actions run #1 (ID `47768064646`) passed dependency installation, Ruff, pytest, API import, Buildx setup, and GHCR login; its image build/publish step was in progress when these notes were updated. Live run: `https://github.com/BinduRajamandri/231FA04598_SET_4/actions/runs/47768064646`. The `gh` CLI is not installed, so status was checked using the public GitHub Actions page/API.

## Experiment Tracking and Orchestration

MLflow experiment: `Ecommerce Product Returns - Set 4`. SQLite tracking database: `mlflow.db`; artifacts: `mlruns/`. The CV winner is registered as `ProductReturnClassifier`, version 3, alias `champion`. Open the experiment UI from this directory:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

The Prefect flow in `pipelines/ml_pipeline.py` runs four separate tasks in order: load data, preprocess/engineer, train and track, evaluate. It completed locally; the full captured log is `evidence/pipeline_run.log`.

## End-to-End Commands

```powershell
python -m src.eda
python -m src.train
python -m pipelines.ml_pipeline *> evidence/pipeline_run.log
python -m ruff check src tests app pipelines
python -m pytest -q
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
docker build -t mlops-api .
docker run -d -p 8000:8000 --name mlops-container mlops-api
```

## Workflow Architecture

```text
ecommerce_returns.csv
        |
        v
EDA + validity checks -----> evidence/ (reports, plots)
        |
        v
Feature engineering -> ColumnTransformer -> stratified train/test
        |                                      |
        |                                      +-> CV + GridSearchCV
        |                                              |
        v                                              v
     Prefect tasks --------------------------> MLflow runs + registry
                                                       |
                                                       v
                                          best_model.joblib
                                                       |
                                                       v
                                            FastAPI /predict
                                            FastAPI /health
                                                       |
                                                       v
                                                 Docker image

Git push / pull request -> GitHub Actions -> Ruff -> pytest -> image build
                                      push to main -> GHCR publish
```

## Key Configuration Notes

- **Preprocessing:** median imputation + standard scaling for numeric inputs; most-frequent imputation + one-hot encoding for categories; unknown categories are ignored.
- **Model selection:** five-fold stratified CV weighted F1; held-out test is used only for the final results above.
- **Registry:** MLflow model `ProductReturnClassifier`, alias `champion`.
- **API:** strict input schema rejects extra fields; missing feature values are allowed and imputed by the fitted pipeline.
- **CI:** Ruff + pytest + import check precede Docker build; GHCR publishing runs only on push.
- **Docker:** Python 3.11 slim, pinned runtime requirements, non-root user, port 8000.
# Favorita Store Sales – End-to-End MLOps (Single Reference Guide)

This README is the single source of truth for setup, execution, and deployment. It follows the assignment rules: UV-only, no notebooks, chronological 35/35/30 split, remote MLflow (EC2 + Neon + S3), three registered models, FastAPI serving, and drift analysis.

## Project Layout
```
.
├── data/
│   ├── raw/          # symlinks/copies to Kaggle CSVs (not committed)
│   └── processed/    # cleaned + split data
├── src/
│   ├── data_preparation/  # make_dataset.py (merge/clean/encode)
│   ├── splitting/         # create_splits.py (35/35/30 time split)
│   ├── automl/            # run_h2o_automl.py
│   ├── training/          # train_model1/2/3.py
│   ├── api/               # FastAPI app
│   └── drift/             # analyze_drift.py
├── scripts/               # helper bash scripts
├── mlflow/SETUP_GUIDE.md  # detailed EC2 + Neon + S3 setup (reference)
├── screenshots/           # proof assets (S3, IAM, EC2, Neon, splits)
└── README.md              # this file
```

## Prerequisites
- Python 3.10+
- UV package manager (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- Kaggle “Store Sales - Time Series Forecasting” data under `store-sales-time-series-forecasting/`
- Remote MLflow infra (EC2 + Neon + S3) — see `mlflow/SETUP_GUIDE.md`
- SSH key `mlflow-key.pem` is in the project root (run `chmod 400 mlflow-key.pem`; do **not** commit it)

## Quick Start (Local)
1) Create environment & install deps
```bash
uv venv
source .venv/bin/activate
uv pip install -e .
```

2) Link data (keep large CSVs out of git)
```bash
cd data/raw
ln -s ../../store-sales-time-series-forecasting/train.csv train.csv
ln -s ../../store-sales-time-series-forecasting/stores.csv stores.csv
ln -s ../../store-sales-time-series-forecasting/oil.csv oil.csv
ln -s ../../store-sales-time-series-forecasting/holidays_events.csv holidays_events.csv
cd ../..
```

3) Environment variables (create `.env`, never commit secrets)
```
MLFLOW_TRACKING_URI=http://<EC2_PUBLIC_IP>:5000
MLFLOW_BACKEND_STORE_URI=postgresql://<neon_user>:<pwd>@<neon_host>/<db>?sslmode=require
MLFLOW_DEFAULT_ARTIFACT_ROOT=s3://<your-bucket>/mlflow
AWS_ACCESS_KEY_ID=<iam-access-key>
AWS_SECRET_ACCESS_KEY=<iam-secret-key>
AWS_DEFAULT_REGION=eu-north-1   # match your bucket/EC2 region
```
For offline tests you can set `MLFLOW_TRACKING_URI=file:./mlflow/mlruns`.

4) Run the full pipeline
```bash
./scripts/run_pipeline.sh
```

![Alt text for the image](/screenshots/step%201.png "Optional title text")

![Alt text for the image](/screenshots/step%204.png "Optional title text")

This executes: clean → split (35/35/30) → H2O AutoML → train three models → drift analysis.

## Remote MLflow (brief)
- Detailed, stepwise provisioning is in `mlflow/SETUP_GUIDE.md` (kept as a separate reference). Use your own bucket, region, and credentials.
- After provisioning EC2 + Neon + S3, export the env vars above and start the MLflow service on EC2 (guide includes a systemd unit).
- Security group: allow SSH and TCP 5000 from your IP; avoid wide-open rules in production.

## Core Scripts (what they do)
- `src/data_preparation/make_dataset.py`: merge train + stores + oil + holidays, normalize text, interpolate oil, handle transferred holidays, cap outliers, encode categoricals, save `data/processed/final_cleaned.csv`.
- `src/splitting/create_splits.py`: chronological 35/35/30 split; saves `train.csv`, `validate.csv`, `test.csv`.
- `src/automl/run_h2o_automl.py`: H2O AutoML on training set only; saves leaderboard and top-3 model types.
- `src/training/train_model1.py` (XGBoost), `train_model2.py` (RandomForest), `train_model3.py` (GradientBoosting): train, eval on val+test, log RMSE/MAE/R² + plots to MLflow, register models. Experiment: `favorita-store-sales-regression`.
- `src/api/main.py`: FastAPI with `/predict_model1|2|3`, single or batch JSON, returns prediction + model metadata.
- `src/drift/analyze_drift.py`: Evidently data/target/performance drift using post-test (or fallback last 6 months) window; HTML reports in `results/`.


## Typical Commands
```bash
# 1) Clean
python src/data_preparation/make_dataset.py
# 2) Split
python src/splitting/create_splits.py
# 3) AutoML
python src/automl/run_h2o_automl.py
# 4) Train three models
python src/training/train_model1.py
python src/training/train_model2.py
python src/training/train_model3.py
# 5) Drift
python src/drift/analyze_drift.py
# 6) Serve API
./scripts/start_api.sh   # or: uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

![Alt text for the image](/screenshots/model1.png "Optional title text")

![Alt text for the image](/screenshots/model2.png "Optional title text")

![Alt text for the image](/screenshots/model3.png "Optional title text")

![Alt text for the image](/screenshots/drift.png "Optional title text")

![Alt text for the image](/screenshots/api.png "Optional title text")

![Alt text for the image](/screenshots/api_health.png "Optional title text")

## FastAPI Usage
- Health: `GET http://localhost:8000/health`
- Single prediction (model1):
```bash
curl -X POST http://localhost:8000/predict_model1 \
  -H "Content-Type: application/json" \
  -d '{"date":"2017-08-15","store_nbr":1,"family":"AUTOMOTIVE","onpromotion":0,
       "city":"Quito","state":"Pichincha","type":"D","cluster":13,
       "dcoilwtico":50.5,"is_holiday":false}'
```
- Batch: send `{"records":[...same schema...]}` to `/predict_model1|2|3`.
- Python client: `python scripts/example_api_client.py`.

```bash
python scripts/example_api_client.py
```
![Alt text for the image](/screenshots/example_api.png "Optional title text")

![Alt text for the image](/screenshots/example_api_response.png "Optional title text")

## Results (local run, MLflow logged)
- Model 1 – XGBoost: Val RMSE 106.87, Test RMSE 107.61, R² 0.8510 (champion)
- Model 2 – Random Forest: Val RMSE 135.19, Test RMSE 150.47, R² 0.7087
- Model 3 – Gradient Boosting: Val RMSE 124.58, Test RMSE 125.74, R² 0.7966
- Drift: data_drift_report.html, target_drift_report.html, drift_summary.txt generated (performance drift skipped due to Evidently preset compatibility)

## Model Comparison & Registry
1) Open MLflow UI (`$MLFLOW_TRACKING_URI`), experiment `favorita-store-sales-regression`.
2) Compare runs on validation/test RMSE/MAE/R²; pick the champion.
3) Models registered as `xgb-regressor`, `random-forest-regressor`, `gradient-boosting-regressor`.
4) Document champion choice and metrics; add supporting screenshots to `screenshots/`.

## Drift & Production Simulation
- Drift uses data after the test period (or last ~6 months of test if nothing newer).
- Outputs: `results/data_drift_report.html`, `target_drift_report.html`, `performance_drift_report.html` (if model loaded), and `drift_summary.txt`.

## Security Notes
- Keep `mlflow-key.pem` private (`chmod 400 mlflow-key.pem`).
- Do not commit `.env` or credentials; rotate IAM keys and restrict SG ingress.
- Enable bucket encryption; prefer IP-restricted rules.

## Screenshots
Proof assets (S3/IAM/EC2/Neon/setup and data splits) live in `screenshots/`. Use them when preparing submission evidence.

## Need Infra Steps?
Refer to `mlflow/SETUP_GUIDE.md` for the detailed EC2/Neon/S3 provisioning and service startup instructions (kept as a companion reference for this project). Use your own bucket, region, and credentials. 


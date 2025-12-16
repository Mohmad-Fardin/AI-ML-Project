# Favorita Store Sales MLOps Project - Video Script (6 minutes)

## 0:00 - 0:30 | Introduction

**Actions:**
- Show project directory structure in VS Code
- Display README.md briefly
- Show final project requirements document

**Script:**
"Hi, this is my MLOps project for Favorita Store Sales forecasting. I'm building an end-to-end machine learning pipeline that includes data preprocessing, model training, experiment tracking with remote MLflow, and production deployment using FastAPI. The project uses UV for environment management, follows a strict 35-35-30 time-based data split, and implements three regression models for comparison. Let me walk you through the complete workflow."

---

## 0:30 - 1:00 | Data Preparation and Cleaning

**Actions:**
- Open `src/data_preparation/make_dataset.py` in VS Code
- Show the main cleaning functions
- Run the script: `python src/data_preparation/make_dataset.py`
- Show output logs showing data cleaning steps
- Open `data/processed/final_cleaned.csv` to show cleaned data

**Script:**
"First, I'll prepare the data. This script merges four datasets: train, stores, oil prices, and holidays. It handles missing values, normalizes text fields, interpolates oil prices, and creates date features. The script also handles outliers using the IQR method and encodes categorical variables. As you can see, it processes over 3 million rows and outputs a cleaned dataset ready for splitting."

---

## 1:00 - 1:30 | Time-Based Data Splitting

**Actions:**
- Open `src/splitting/create_splits.py` in VS Code
- Highlight the chronological sorting and split logic
- Run the script: `python src/splitting/create_splits.py`
- Show the output showing train/validation/test row counts
- Open `data/processed/` folder showing train.csv, validate.csv, test.csv

**Script:**
"Next, I split the data chronologically. Following the assignment requirements, I use a 35-35-30 split: 35% for training, 35% for validation, and 30% for testing. This preserves the time order, which is critical for time series forecasting. The split ensures no data leakage from future to past. As shown here, we have approximately 1 million rows in train, 1 million in validation, and 900,000 in test."

---

## 1:30 - 2:00 | H2O AutoML Analysis

**Actions:**
- Open `src/automl/run_h2o_automl.py` in VS Code
- Show the H2O AutoML configuration
- Run the script: `python src/automl/run_h2o_automl.py`
- Show the leaderboard output in terminal
- Open `results/h2o_automl_leaderboard.csv` or `results/top_3_models.json`

**Script:**
"Now I run H2O AutoML on the training set only, as required. AutoML automatically tests multiple algorithms and identifies the top performers. The leaderboard shows XGBoost ranked first with RMSE of 28.76, followed by GBM and GLM. Based on these results, I selected XGBoost, Random Forest, and Gradient Boosting for manual implementation. This gives us a good mix of ensemble methods to compare."

---

## 2:00 - 3:00 | Model Training and MLflow Tracking

**Actions:**
- Show MLflow tracking URI configuration (environment variables or .env)
- Open `src/training/train_model1.py` briefly
- Run: `python src/training/train_model1.py`
- Show training progress and metrics in terminal
- Open MLflow UI in browser (http://EC2_IP:5000)
- Show the experiment `favorita-store-sales-regression`
- Show the logged run with metrics and artifacts

**Script:**
"Now I train the three models. Each training script loads the data, trains the model, evaluates on validation and test sets, creates evaluation plots, and logs everything to MLflow. As you can see, I'm using a remote MLflow server running on AWS EC2, with Neon PostgreSQL as the backend and S3 for artifact storage. The MLflow UI shows all experiments, metrics, and artifacts in one place. Let me show you the XGBoost results: validation RMSE of 106.87 and test RMSE of 107.61 with an R² of 0.85."

**Quick Training:**
- Mention: "I'll quickly train the other two models" (can speed up or show logs)
- Show model2 and model3 training commands briefly
- Show all three runs in MLflow UI

---

## 3:00 - 3:30 | Model Registry and Comparison

**Actions:**
- In MLflow UI, navigate to Model Registry
- Show all three registered models: xgb-regressor, random-forest-regressor, gradient-boosting-regressor
- Show model versions
- Create a comparison view showing metrics side-by-side
- Show the champion model selection

**Script:**
"All three models are registered in MLflow Model Registry. Here's the comparison: XGBoost has the best test RMSE of 107.61 and R² of 0.8510. Random Forest has 150.47 RMSE, and Gradient Boosting has 125.74 RMSE. XGBoost is clearly the champion, performing 28% better than Random Forest and 14% better than Gradient Boosting. The consistent performance between validation and test sets shows good generalization without overfitting."

---

## 3:30 - 4:30 | Remote MLflow Infrastructure

**Actions:**
- Show AWS Console (S3 bucket, EC2 instance, IAM user) - use screenshots or actual console
- Show Neon PostgreSQL dashboard
- Show EC2 instance running MLflow service
- Show MLflow service status: `sudo systemctl status mlflow` (on EC2 or screenshot)
- Show the MLflow UI accessible remotely

**Script:**
"Let me show you the infrastructure setup. I deployed MLflow on an AWS EC2 instance in the eu-north-1 region. The backend store is Neon PostgreSQL, which provides a managed Postgres database. Artifacts are stored in an S3 bucket. The MLflow service runs as a systemd service, so it starts automatically on boot. The tracking server is accessible at the EC2 public IP on port 5000. This setup allows multiple team members to log experiments to the same centralized location."

---

## 4:30 - 5:00 | FastAPI Deployment

**Actions:**
- Open `src/api/main.py` in VS Code
- Show the endpoint definitions and model loading logic
- Run: `./scripts/start_api.sh` or `uvicorn src.api.main:app --host 0.0.0.0 --port 8000`
- Show API starting up in terminal
- Open browser to `http://localhost:8000/docs` (FastAPI Swagger UI)
- Show the three prediction endpoints
- Run a test prediction using the Swagger UI or curl
- Show the response with prediction and model metadata

**Script:**
"Now I deploy the models using FastAPI. The API loads models directly from MLflow Model Registry, so we always get the latest version. It provides three endpoints, one for each model. The API validates inputs using Pydantic, supports both single and batch predictions, and returns predictions with model metadata including name, version, and timestamp. As you can see, the Swagger UI makes it easy to test the endpoints. Let me make a prediction - the API returns the predicted sales value along with which model and version was used."

---

## 5:00 - 5:30 | Model Drift Analysis

**Actions:**
- Open `src/drift/analyze_drift.py` in VS Code
- Show the Evidently imports and drift analysis functions
- Run: `python src/drift/analyze_drift.py`
- Show the output logs
- Open `results/data_drift_report.html` in browser
- Show `results/target_drift_report.html`
- Briefly show `results/drift_summary.txt`

**Script:**
"For production monitoring, I implemented drift analysis using Evidently AI. The script compares production data against the training baseline to detect data drift and target drift. It generates HTML reports that can be integrated into monitoring dashboards. This helps identify when the data distribution changes, which might require model retraining. The reports show statistical comparisons and drift metrics for each feature."

---

## 5:30 - 6:00 | Results Summary and Conclusion

**Actions:**
- Show a summary slide or document with key metrics
- Show the model comparison table
- Show project structure in VS Code
- Show README.md highlighting key achievements
- Show GitHub repository (if applicable)

**Script:**
"To summarize: I successfully built a complete MLOps pipeline that processes 3 million rows of sales data, trains three models, tracks experiments remotely, and serves predictions via API. The champion XGBoost model achieves 85% R² on test data. The entire pipeline is production-ready with proper error handling, logging, and monitoring. All code follows best practices with type hints, docstrings, and modular design. The project demonstrates end-to-end MLOps capabilities from data preparation to production deployment. Thank you for watching!"

---

## Notes for Recording:

1. **Screen Recording Tips:**
   - Use clear, readable font sizes in VS Code
   - Zoom in on important code sections
   - Pause briefly when showing outputs
   - Use smooth transitions between sections

2. **Timing:**
   - Keep each section within the allocated time
   - Can speed up long-running commands (use timelapse or skip to results)
   - Focus on workflow, not line-by-line code

3. **What to Emphasize:**
   - The complete end-to-end workflow
   - Remote MLflow infrastructure setup
   - Model comparison and champion selection
   - Production-ready API deployment
   - Drift monitoring for production

4. **If Running Commands Takes Too Long:**
   - Show the command being run
   - Skip to the results/output
   - Use pre-recorded outputs if needed
   - Focus on explaining what's happening rather than waiting

5. **Infrastructure Screenshots:**
   - Can use screenshots from the screenshots/ folder
   - Overlay them during narration
   - Or show actual AWS/Neon consoles if accessible


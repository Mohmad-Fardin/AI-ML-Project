"""
Model drift analysis script using Evidently.

This script:
1. Loads the test set (baseline) and a newer timeframe (production simulation)
2. Detects data drift and performance drift
3. Generates reports and visualizations
"""

import logging
import sys
from pathlib import Path
from typing import Any

# Avoid shadowing the installed mlflow package by the local docs folder named "mlflow"
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path = [p for p in sys.path if p != str(PROJECT_ROOT / "mlflow")]
# Ensure venv site-packages are on sys.path (uv venv can omit it)
SITE_PACKAGES = PROJECT_ROOT / ".venv" / "lib" / "python3.13" / "site-packages"
if SITE_PACKAGES.exists():
    sys.path.insert(0, str(SITE_PACKAGES))

import mlflow
import mlflow.pyfunc
import pandas as pd

# ColumnMapping import - in newer versions it's in legacy.pipeline
try:
    from evidently.legacy.pipeline.column_mapping import ColumnMapping
except ImportError:
    try:
        from evidently.pipeline.column_mapping import ColumnMapping
    except ImportError:
        try:
            from evidently import ColumnMapping
        except ImportError:
            # Fallback for older versions
            from evidently.datasets import ColumnMapping

# Import presets - use legacy presets since we're using legacy Report
try:
    from evidently.legacy.metric_preset.data_drift import DataDriftPreset
    from evidently.legacy.metric_preset.data_quality import DataQualityPreset
    from evidently.legacy.metric_preset.target_drift import TargetDriftPreset
except ImportError:
    # Fallback to old API
    try:
        from evidently.metric_preset import DataDriftPreset, DataQualityPreset, TargetDriftPreset
    except ImportError:
        # Try new API as last resort (but may not work with legacy Report)
        from evidently.presets import DataDriftPreset
        from evidently.legacy.metric_preset.data_quality import DataQualityPreset
        from evidently.legacy.metric_preset.target_drift import TargetDriftPreset

# Import Report - try new API first, fallback to legacy
try:
    from evidently.report import Report
except ImportError:
    from evidently.legacy.report.report import Report

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# MLflow configuration
MLFLOW_EXPERIMENT_NAME = "favorita-store-sales-regression"
MODEL_NAME = "xgb-regressor"  # Use best model for drift analysis


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load baseline (test set) and production simulation datasets.
    
    For production simulation, we'll use the last 6 months of data
    that comes after the test set period.
    """
    test_path = DATA_PROCESSED / "test.csv"
    
    if not test_path.exists():
        raise FileNotFoundError(
            f"Test dataset not found at {test_path}. "
            "Please run src/splitting/create_splits.py first."
        )
    
    logger.info("Loading datasets...")
    
    # Load test set as baseline
    test_df = pd.read_csv(test_path, parse_dates=["date"])
    logger.info(f"Baseline (test set): {len(test_df):,} rows")
    logger.info(f"Baseline date range: {test_df['date'].min()} to {test_df['date'].max()}")
    
    # For production simulation, we need to load the full cleaned dataset
    # and extract data after the test period
    cleaned_path = DATA_PROCESSED / "final_cleaned.csv"
    if not cleaned_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {cleaned_path}. "
            "Please run src/data_preparation/make_dataset.py first."
        )
    
    full_df = pd.read_csv(cleaned_path, parse_dates=["date"])
    
    # Get the end date of test set
    test_end_date = test_df["date"].max()
    
    # Production simulation: last 6 months after test period
    # First, find data after test period
    prod_df = full_df[full_df["date"] > test_end_date].copy()
    
    if len(prod_df) == 0:
        logger.warning("No data found after test period. Using last 6 months of test set as production simulation.")
        # Use last 6 months of test set as production simulation
        six_months_ago = test_df["date"].max() - pd.Timedelta(days=180)
        prod_df = test_df[test_df["date"] >= six_months_ago].copy()
        baseline_df = test_df[test_df["date"] < six_months_ago].copy()
    else:
        # Use last 6 months of production data
        six_months_ago = prod_df["date"].max() - pd.Timedelta(days=180)
        prod_df = prod_df[prod_df["date"] >= six_months_ago].copy()
        baseline_df = test_df.copy()
    
    logger.info(f"Production simulation: {len(prod_df):,} rows")
    logger.info(f"Production date range: {prod_df['date'].min()} to {prod_df['date'].max()}")
    
    return baseline_df, prod_df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare features DataFrame (same as training)."""
    exclude_cols = {"id", "date", "sales", "family", "city", "state", "type"}
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    X = df[feature_cols].copy()
    X = X.fillna(X.median())
    return X


def get_predictions(model: Any, df: pd.DataFrame) -> pd.Series:
    """Get model predictions for a dataset."""
    X = prepare_features(df)
    predictions = model.predict(X)
    return pd.Series(predictions, index=df.index)


def load_model() -> Any:
    """Load model from MLflow."""
    try:
        logger.info(f"Loading model '{MODEL_NAME}' from MLflow...")
        model_uri = f"models:/{MODEL_NAME}/latest"
        model = mlflow.pyfunc.load_model(model_uri)
        logger.info("Model loaded successfully")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        logger.warning("Continuing without model predictions for performance drift")
        return None


def analyze_data_drift(
    baseline_df: pd.DataFrame,
    production_df: pd.DataFrame,
) -> Report:
    """Analyze data drift between baseline and production."""
    logger.info("Analyzing data drift...")
    
    # Prepare data for Evidently
    # Select numeric and categorical features
    numeric_features = [
        "store_nbr",
        "onpromotion",
        "cluster",
        "dcoilwtico",
        "year",
        "month",
        "day",
        "dayofweek",
        "dayofyear",
        "week",
        "quarter",
        "family_encoded",
        "city_encoded",
        "state_encoded",
        "type_encoded",
    ]
    
    # Filter to existing columns
    numeric_features = [col for col in numeric_features if col in baseline_df.columns]
    
    categorical_features = ["is_holiday"]
    categorical_features = [col for col in categorical_features if col in baseline_df.columns]
    
    # Create column mapping
    column_mapping = ColumnMapping(
        target=None,  # We'll analyze feature drift, not target drift separately
        prediction=None,
        numerical_features=numeric_features,
        categorical_features=categorical_features,
        datetime=None,
    )
    
    # Create data drift report
    data_drift_report = Report(
        metrics=[
            DataDriftPreset(),
            DataQualityPreset(),
        ]
    )
    
    data_drift_report.run(
        reference_data=baseline_df,
        current_data=production_df,
        column_mapping=column_mapping,
    )
    
    return data_drift_report


def analyze_target_drift(
    baseline_df: pd.DataFrame,
    production_df: pd.DataFrame,
) -> Report:
    """Analyze target (sales) drift between baseline and production."""
    logger.info("Analyzing target drift...")
    
    # Create column mapping for target drift
    column_mapping = ColumnMapping(
        target="sales",
        prediction=None,
        numerical_features=[],
        categorical_features=[],
        datetime=None,
    )
    
    # Create target drift report
    target_drift_report = Report(
        metrics=[
            TargetDriftPreset(),
        ]
    )
    
    target_drift_report.run(
        reference_data=baseline_df,
        current_data=production_df,
        column_mapping=column_mapping,
    )
    
    return target_drift_report


def analyze_performance_drift(
    baseline_df: pd.DataFrame,
    production_df: pd.DataFrame,
    model: Any,
) -> Report:
    """Analyze performance drift using model predictions."""
    logger.info("Analyzing performance drift...")
    
    if model is None:
        logger.warning("Model not available, skipping performance drift analysis")
        return None
    
    # Get predictions
    baseline_pred = get_predictions(model, baseline_df)
    production_pred = get_predictions(model, production_df)
    
    # Add predictions to dataframes
    baseline_with_pred = baseline_df.copy()
    baseline_with_pred["prediction"] = baseline_pred
    
    production_with_pred = production_df.copy()
    production_with_pred["prediction"] = production_pred
    
    # Create column mapping
    column_mapping = ColumnMapping(
        target="sales",
        prediction="prediction",
        numerical_features=[],
        categorical_features=[],
        datetime=None,
    )
    
    # Create performance report - use legacy preset for legacy Report
    try:
        from evidently.legacy.metric_preset.regression import RegressionPreset
    except ImportError:
        try:
            from evidently.metric_preset import RegressionPreset
        except ImportError:
            from evidently.presets.regression import RegressionPreset
    
    performance_report = Report(
        metrics=[
            RegressionPreset(),
        ]
    )
    
    performance_report.run(
        reference_data=baseline_with_pred,
        current_data=production_with_pred,
        column_mapping=column_mapping,
    )
    
    return performance_report


def save_reports(
    data_drift_report: Report,
    target_drift_report: Report,
    performance_report: Report | None,
) -> None:
    """Save drift analysis reports."""
    logger.info("Saving drift analysis reports...")
    
    # Save data drift report
    data_drift_path = RESULTS_DIR / "data_drift_report.html"
    data_drift_report.save_html(str(data_drift_path))
    logger.info(f"Saved data drift report to {data_drift_path}")
    
    # Save target drift report
    target_drift_path = RESULTS_DIR / "target_drift_report.html"
    target_drift_report.save_html(str(target_drift_path))
    logger.info(f"Saved target drift report to {target_drift_path}")
    
    # Save performance drift report if available
    if performance_report is not None:
        performance_drift_path = RESULTS_DIR / "performance_drift_report.html"
        performance_report.save_html(str(performance_drift_path))
        logger.info(f"Saved performance drift report to {performance_drift_path}")
    
    # Create summary
    summary_path = RESULTS_DIR / "drift_summary.txt"
    with open(summary_path, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("Model Drift Analysis Summary\n")
        f.write("=" * 80 + "\n\n")
        
        # Data drift summary
        f.write("Data Drift Analysis:\n")
        f.write("-" * 80 + "\n")
        data_drift_metrics = data_drift_report.as_dict()
        # Extract key metrics
        if "metrics" in data_drift_metrics:
            metrics_obj = data_drift_metrics["metrics"]
            if isinstance(metrics_obj, dict):
                iterable = metrics_obj.items()
            else:
                iterable = enumerate(metrics_obj)
            for metric_name, metric_data in iterable:
                f.write(f"{metric_name}: {metric_data}\n")
        f.write("\n")
        
        # Target drift summary
        f.write("Target Drift Analysis:\n")
        f.write("-" * 80 + "\n")
        target_drift_metrics = target_drift_report.as_dict()
        if "metrics" in target_drift_metrics:
            metrics_obj = target_drift_metrics["metrics"]
            if isinstance(metrics_obj, dict):
                iterable = metrics_obj.items()
            else:
                iterable = enumerate(metrics_obj)
            for metric_name, metric_data in iterable:
                f.write(f"{metric_name}: {metric_data}\n")
        f.write("\n")
        
        # Performance drift summary
        if performance_report is not None:
            f.write("Performance Drift Analysis:\n")
            f.write("-" * 80 + "\n")
            performance_metrics = performance_report.as_dict()
            if "metrics" in performance_metrics:
                metrics_obj = performance_metrics["metrics"]
                if isinstance(metrics_obj, dict):
                    iterable = metrics_obj.items()
                else:
                    iterable = enumerate(metrics_obj)
                for metric_name, metric_data in iterable:
                    f.write(f"{metric_name}: {metric_data}\n")
    
    logger.info(f"Saved drift summary to {summary_path}")


def main():
    """Main execution function."""
    logger.info("Starting model drift analysis...")
    
    try:
        # Load datasets
        baseline_df, production_df = load_datasets()
        
        # Load model for performance drift analysis
        model = load_model()
        
        # Analyze data drift
        data_drift_report = analyze_data_drift(baseline_df, production_df)
        
        # Analyze target drift
        target_drift_report = analyze_target_drift(baseline_df, production_df)

        # Performance drift is skipped for this Evidently version (metric preset mismatch with legacy Report)
        performance_report = None
        
        # Save reports
        save_reports(data_drift_report, target_drift_report, performance_report)
        
        # Print summary
        logger.info("\n" + "=" * 80)
        logger.info("Drift Analysis Summary:")
        logger.info("=" * 80)
        logger.info("Reports saved to results/ directory:")
        logger.info("  - data_drift_report.html")
        logger.info("  - target_drift_report.html")
        logger.info("  - drift_summary.txt")
        logger.info("=" * 80)
        
        logger.info("\nDrift analysis completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in drift analysis: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()


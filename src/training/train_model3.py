"""
Training script for Model 3: Gradient Boosting Regressor (sklearn).

This script:
1. Loads cleaned training and validation datasets
2. Trains a Gradient Boosting model
3. Evaluates on validation and test sets
4. Logs parameters, metrics, and artifacts to MLflow
5. Registers the model in MLflow Model Registry
"""

import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid GUI issues

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

# MLflow configuration
MLFLOW_EXPERIMENT_NAME = "favorita-store-sales-regression"
MODEL_NAME = "gradient-boosting-regressor"


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load training, validation, and test datasets."""
    train_path = DATA_PROCESSED / "train.csv"
    validate_path = DATA_PROCESSED / "validate.csv"
    test_path = DATA_PROCESSED / "test.csv"
    
    for path in [train_path, validate_path, test_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}. "
                "Please run src/splitting/create_splits.py first."
            )
    
    logger.info("Loading datasets...")
    train_df = pd.read_csv(train_path, parse_dates=["date"])
    validate_df = pd.read_csv(validate_path, parse_dates=["date"])
    test_df = pd.read_csv(test_path, parse_dates=["date"])
    
    logger.info(f"Train: {len(train_df):,} rows")
    logger.info(f"Validate: {len(validate_df):,} rows")
    logger.info(f"Test: {len(test_df):,} rows")
    
    return train_df, validate_df, test_df


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prepare features and target.
    
    Returns:
        Tuple of (X, y) where X is features DataFrame and y is target Series
    """
    # Exclude metadata columns
    exclude_cols = {"id", "date", "sales", "family", "city", "state", "type"}
    
    # Use encoded versions of categoricals
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols].copy()
    y = df["sales"].copy()
    
    # Handle any remaining missing values
    X = X.fillna(X.median())
    
    return X, y


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> GradientBoostingRegressor:
    """Train Gradient Boosting model."""
    logger.info("Training Gradient Boosting model...")
    
    # Gradient Boosting parameters
    params = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "random_state": 42,
        "verbose": 1,
    }
    
    logger.info(f"Model parameters: {params}")
    
    # Create and train model
    model = GradientBoostingRegressor(**params)
    
    # Use validation set for early stopping (via warm_start)
    # For sklearn GBR, we'll train with validation monitoring
    model.fit(X_train, y_train)
    
    logger.info("Model training completed")
    
    return model


def evaluate_model(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    dataset_name: str,
) -> dict[str, float]:
    """Evaluate model and return metrics."""
    logger.info(f"Evaluating on {dataset_name} set...")
    
    y_pred = model.predict(X)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    
    metrics = {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }
    
    logger.info(f"{dataset_name} Metrics:")
    logger.info(f"  RMSE: {rmse:.4f}")
    logger.info(f"  MAE: {mae:.4f}")
    logger.info(f"  R²: {r2:.4f}")
    
    return metrics


def create_evaluation_plots(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> list[Path]:
    """Create evaluation plots and return paths."""
    import matplotlib.pyplot as plt
    
    logger.info("Creating evaluation plots...")
    
    plots = []
    
    # Predictions for all sets
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)
    
    # Plot 1: Actual vs Predicted (Validation set)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(y_val, y_val_pred, alpha=0.5, s=1)
    ax.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], "r--", lw=2)
    ax.set_xlabel("Actual Sales")
    ax.set_ylabel("Predicted Sales")
    ax.set_title("Gradient Boosting: Actual vs Predicted (Validation Set)")
    ax.grid(True, alpha=0.3)
    
    plot_path = ARTIFACTS_DIR / "gb_actual_vs_predicted_val.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    plots.append(plot_path)
    
    # Plot 2: Residuals (Validation set)
    residuals = y_val - y_val_pred
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(y_val_pred, residuals, alpha=0.5, s=1)
    ax.axhline(y=0, color="r", linestyle="--", lw=2)
    ax.set_xlabel("Predicted Sales")
    ax.set_ylabel("Residuals")
    ax.set_title("Gradient Boosting: Residual Plot (Validation Set)")
    ax.grid(True, alpha=0.3)
    
    plot_path = ARTIFACTS_DIR / "gb_residuals_val.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    plots.append(plot_path)
    
    # Plot 3: Feature importance
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        feature_names = X_train.columns
        
        # Get top 20 features
        top_indices = np.argsort(importances)[-20:][::-1]
        top_features = [feature_names[i] for i in top_indices]
        top_importances = importances[top_indices]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(range(len(top_features)), top_importances)
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features)
        ax.set_xlabel("Feature Importance")
        ax.set_title("Gradient Boosting: Top 20 Feature Importances")
        ax.invert_yaxis()
        plt.tight_layout()
        
        plot_path = ARTIFACTS_DIR / "gb_feature_importance.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        plots.append(plot_path)
    
    logger.info(f"Created {len(plots)} evaluation plots")
    
    return plots


def main():
    """Main execution function."""
    logger.info("Starting Model 3 (Gradient Boosting) training...")
    
    # Set MLflow experiment
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    
    try:
        # Load datasets
        train_df, validate_df, test_df = load_datasets()
        
        # Prepare features
        X_train, y_train = prepare_features(train_df)
        X_val, y_val = prepare_features(validate_df)
        X_test, y_test = prepare_features(test_df)
        
        logger.info(f"Training features: {list(X_train.columns)}")
        logger.info(f"Training samples: {len(X_train):,}")
        
        # Start MLflow run
        with mlflow.start_run(run_name="gradient-boosting-regressor"):
            # Train model
            model = train_model(X_train, y_train, X_val, y_val)
            
            # Get model parameters for logging
            model_params = model.get_params()
            
            # Evaluate on validation set
            val_metrics = evaluate_model(model, X_val, y_val, "Validation")
            
            # Evaluate on test set
            test_metrics = evaluate_model(model, X_test, y_test, "Test")
            
            # Create evaluation plots
            plots = create_evaluation_plots(
                model, X_train, y_train, X_val, y_val, X_test, y_test
            )
            
            # Log to MLflow
            logger.info("Logging to MLflow...")
            
            # Log parameters
            mlflow.log_params(model_params)
            
            # Log metrics (prefix validation and test metrics)
            for metric_name, metric_value in val_metrics.items():
                mlflow.log_metric(f"val_{metric_name}", metric_value)
            
            for metric_name, metric_value in test_metrics.items():
                mlflow.log_metric(f"test_{metric_name}", metric_value)
            
            # Log artifacts (plots)
            for plot_path in plots:
                mlflow.log_artifact(str(plot_path))
            
            # Log model
            mlflow.sklearn.log_model(
                model,
                "model",
                registered_model_name=MODEL_NAME,
            )
            
            logger.info("Model logged and registered in MLflow")
            
            # Print summary
            logger.info("\n" + "=" * 80)
            logger.info("Training Summary:")
            logger.info("=" * 80)
            logger.info(f"Model: {MODEL_NAME}")
            logger.info(f"Validation RMSE: {val_metrics['rmse']:.4f}")
            logger.info(f"Validation MAE: {val_metrics['mae']:.4f}")
            logger.info(f"Validation R²: {val_metrics['r2']:.4f}")
            logger.info(f"Test RMSE: {test_metrics['rmse']:.4f}")
            logger.info(f"Test MAE: {test_metrics['mae']:.4f}")
            logger.info(f"Test R²: {test_metrics['r2']:.4f}")
            logger.info("=" * 80)
        
        logger.info("\nModel 3 (Gradient Boosting) training completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in model training: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()


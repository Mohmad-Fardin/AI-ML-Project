"""
H2O AutoML analysis script.

Runs H2O AutoML on the training dataset only to identify the top 3 model types
based on RMSE or MAE metrics.
"""

import logging
import sys
from pathlib import Path
from typing import Any

import h2o
import pandas as pd
from h2o.automl import H2OAutoML

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def load_training_data() -> pd.DataFrame:
    """Load the training dataset."""
    train_path = DATA_PROCESSED / "train.csv"
    
    if not train_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found at {train_path}. "
            "Please run src/splitting/create_splits.py first."
        )
    
    logger.info(f"Loading training dataset from {train_path}")
    df = pd.read_csv(train_path, parse_dates=["date"])
    logger.info(f"Loaded {len(df):,} rows, {len(df.columns)} columns")
    
    return df


def prepare_features(df: pd.DataFrame) -> tuple[list[str], str]:
    """
    Prepare features and target for H2O AutoML.
    
    Returns:
        Tuple of (feature_columns, target_column)
    """
    logger.info("Preparing features for AutoML...")
    
    # Identify target column
    target_col = "sales"
    
    # Columns to exclude from features
    exclude_cols = {
        "id",  # Unique identifier, not a feature
        "date",  # Date is already decomposed into features
        "sales",  # Target variable
        # Keep original categorical columns but use encoded versions
        "family",
        "city",
        "state",
        "type",
    }
    
    # Get all feature columns (exclude target and metadata)
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    logger.info(f"Target column: {target_col}")
    logger.info(f"Feature columns ({len(feature_cols)}): {feature_cols}")
    
    # Check for missing values in features
    missing = df[feature_cols].isnull().sum()
    if missing.sum() > 0:
        logger.warning(f"Missing values in features:\n{missing[missing > 0]}")
        # H2O will handle missing values, but log for awareness
    
    return feature_cols, target_col


def run_automl(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    max_runtime_secs: int = 3600,  # 1 hour default
    max_models: int = 20,
) -> H2OAutoML:
    """
    Run H2O AutoML on the training dataset.
    
    Args:
        train_df: Training DataFrame
        feature_cols: List of feature column names
        target_col: Target column name
        max_runtime_secs: Maximum runtime in seconds
        max_models: Maximum number of models to train
    
    Returns:
        Trained H2OAutoML object
    """
    logger.info("Initializing H2O...")
    h2o.init(nthreads=-1, max_mem_size="8G")
    
    try:
        # Convert pandas DataFrame to H2O Frame
        logger.info("Converting pandas DataFrame to H2O Frame...")
        train_h2o = h2o.H2OFrame(train_df)
        
        # Set target and features
        x = feature_cols
        y = target_col
        
        logger.info(f"Training AutoML with {len(x)} features, target: {y}")
        logger.info(f"Training data: {train_h2o.nrows:,} rows, {train_h2o.ncols} columns")
        logger.info(f"Max runtime: {max_runtime_secs} seconds")
        logger.info(f"Max models: {max_models}")
        
        # Run AutoML
        aml = H2OAutoML(
            max_runtime_secs=max_runtime_secs,
            max_models=max_models,
            seed=42,
            sort_metric="RMSE",  # Primary metric for regression
            stopping_metric="RMSE",
            stopping_tolerance=0.001,
            stopping_rounds=3,
        )
        
        logger.info("Starting AutoML training...")
        aml.train(x=x, y=y, training_frame=train_h2o)
        
        logger.info("AutoML training completed!")
        
        return aml
        
    except Exception as e:
        logger.error(f"Error during AutoML training: {e}", exc_info=True)
        raise
    finally:
        # Note: We don't shutdown H2O here as it might be needed for model inspection
        pass


def analyze_leaderboard(aml: H2OAutoML) -> pd.DataFrame:
    """
    Analyze and display the AutoML leaderboard.
    
    Returns:
        Leaderboard DataFrame
    """
    logger.info("\n" + "=" * 80)
    logger.info("H2O AutoML Leaderboard")
    logger.info("=" * 80)
    
    # Get leaderboard
    leaderboard = aml.leaderboard.as_data_frame()
    
    # Display full leaderboard
    print("\nFull Leaderboard:")
    print(leaderboard.to_string(index=False))
    
    # Save leaderboard to file
    leaderboard_path = RESULTS_DIR / "h2o_automl_leaderboard.csv"
    leaderboard.to_csv(leaderboard_path, index=False)
    logger.info(f"\nSaved leaderboard to {leaderboard_path}")
    
    return leaderboard


def identify_top_models(leaderboard: pd.DataFrame, top_n: int = 3) -> list[dict[str, Any]]:
    """
    Identify the top N model types from the leaderboard.
    
    Args:
        leaderboard: Leaderboard DataFrame
        top_n: Number of top models to identify
    
    Returns:
        List of dictionaries with model information
    """
    logger.info(f"\nIdentifying top {top_n} model types...")
    
    top_models = []
    
    for i in range(min(top_n, len(leaderboard))):
        model_id = leaderboard.iloc[i]["model_id"]
        rmse = leaderboard.iloc[i]["rmse"]
        mae = leaderboard.iloc[i]["mae"] if "mae" in leaderboard.columns else None
        r2 = leaderboard.iloc[i]["mean_residual_deviance"] if "mean_residual_deviance" in leaderboard.columns else None
        
        # Extract model type from model_id (e.g., "GBM_grid_1" -> "GBM")
        model_type = model_id.split("_")[0] if "_" in model_id else model_id
        
        model_info = {
            "rank": i + 1,
            "model_id": model_id,
            "model_type": model_type,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
        }
        
        top_models.append(model_info)
        
        logger.info(f"\nRank {i + 1}:")
        logger.info(f"  Model ID: {model_id}")
        logger.info(f"  Model Type: {model_type}")
        logger.info(f"  RMSE: {rmse:.4f}")
        if mae:
            logger.info(f"  MAE: {mae:.4f}")
        if r2:
            logger.info(f"  R²: {r2:.4f}")
    
    # Get unique model types (in case top 3 are all same type)
    unique_types = list({m["model_type"] for m in top_models})
    logger.info(f"\nUnique model types in top {top_n}: {unique_types}")
    
    # If we have fewer than top_n unique types, we may need to look further
    if len(unique_types) < top_n:
        logger.info("Looking for additional unique model types in leaderboard...")
        seen_types = set(unique_types)
        
        for i in range(top_n, len(leaderboard)):
            model_id = leaderboard.iloc[i]["model_id"]
            model_type = model_id.split("_")[0] if "_" in model_id else model_id
            
            if model_type not in seen_types:
                seen_types.add(model_type)
                rmse = leaderboard.iloc[i]["rmse"]
                mae = leaderboard.iloc[i]["mae"] if "mae" in leaderboard.columns else None
                
                model_info = {
                    "rank": i + 1,
                    "model_id": model_id,
                    "model_type": model_type,
                    "rmse": rmse,
                    "mae": mae,
                }
                top_models.append(model_info)
                logger.info(f"  Found {model_type} at rank {i + 1} (RMSE: {rmse:.4f})")
                
                if len(seen_types) >= top_n:
                    break
    
    # Save top models info
    import json
    
    top_models_path = RESULTS_DIR / "top_3_models.json"
    with open(top_models_path, "w") as f:
        json.dump(top_models[:top_n], f, indent=2, default=str)
    logger.info(f"\nSaved top {top_n} models info to {top_models_path}")
    
    return top_models[:top_n]


def main():
    """Main execution function."""
    logger.info("Starting H2O AutoML analysis...")
    
    try:
        # Load training data
        train_df = load_training_data()
        
        # Prepare features
        feature_cols, target_col = prepare_features(train_df)
        
        # Run AutoML
        # Note: Adjust max_runtime_secs based on dataset size and available time
        # For large datasets, you may want to reduce this or use max_models instead
        aml = run_automl(
            train_df=train_df,
            feature_cols=feature_cols,
            target_col=target_col,
            max_runtime_secs=3600,  # 1 hour
            max_models=20,
        )
        
        # Analyze leaderboard
        leaderboard = analyze_leaderboard(aml)
        
        # Identify top 3 models
        top_models = identify_top_models(leaderboard, top_n=3)
        
        logger.info("\n" + "=" * 80)
        logger.info("Top 3 Model Types Selected:")
        logger.info("=" * 80)
        for model in top_models:
            logger.info(f"{model['model_type']} (Rank {model['rank']}, RMSE: {model['rmse']:.4f})")
        
        logger.info("\nH2O AutoML analysis completed successfully!")
        logger.info("Next step: Implement manual training scripts for the top 3 model types")
        
    except Exception as e:
        logger.error(f"Error in AutoML analysis: {e}", exc_info=True)
        sys.exit(1)
    finally:
        # Shutdown H2O
        try:
            h2o.cluster().shutdown()
        except:
            pass


if __name__ == "__main__":
    main()


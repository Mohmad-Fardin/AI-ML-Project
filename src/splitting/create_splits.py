"""
Time-based data splitting script.

Implements the exact chronological split rule:
- First 35% of timeframe → Training set
- Next 35% → Validation set
- Final 30% → Test set

The split is based on chronological proportion of the date range,
not on row count, to preserve time order.
"""

import logging
import sys
from pathlib import Path

import pandas as pd

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"


def load_cleaned_data() -> pd.DataFrame:
    """Load the cleaned dataset."""
    input_path = DATA_PROCESSED / "final_cleaned.csv"
    
    if not input_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {input_path}. "
            "Please run src/data_preparation/make_dataset.py first."
        )
    
    logger.info(f"Loading cleaned dataset from {input_path}")
    df = pd.read_csv(input_path, parse_dates=["date"])
    logger.info(f"Loaded {len(df):,} rows")
    
    return df


def create_time_based_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create time-based splits: 35% train, 35% validation, 30% test.
    
    The split is based on chronological date range, not row count.
    This ensures proper time ordering for time series forecasting.
    
    Args:
        df: DataFrame sorted by date
        
    Returns:
        Tuple of (train_df, validate_df, test_df)
    """
    logger.info("Creating time-based splits...")
    
    # Ensure data is sorted by date in ascending order
    df_sorted = df.sort_values("date").reset_index(drop=True)
    
    # Get the date range
    min_date = df_sorted["date"].min()
    max_date = df_sorted["date"].max()
    total_days = (max_date - min_date).days + 1  # Inclusive
    
    logger.info(f"Date range: {min_date.date()} to {max_date.date()}")
    logger.info(f"Total days in dataset: {total_days}")
    
    # Calculate split points based on chronological proportion
    # First 35% of timeframe → Training set
    train_end_days = int(total_days * 0.35)
    train_end_date = min_date + pd.Timedelta(days=train_end_days)
    
    # Next 35% → Validation set (35% to 70%)
    validate_end_days = int(total_days * 0.70)
    validate_end_date = min_date + pd.Timedelta(days=validate_end_days)
    
    # Final 30% → Test set (70% to 100%)
    # test_end_date = max_date (implicit)
    
    logger.info(f"Train period: {min_date.date()} to {train_end_date.date()} (35%)")
    logger.info(f"Validation period: {train_end_date.date()} to {validate_end_date.date()} (35%)")
    logger.info(f"Test period: {validate_end_date.date()} to {max_date.date()} (30%)")
    
    # Split the data based on date thresholds
    # Training set: dates <= train_end_date
    train_df = df_sorted[df_sorted["date"] <= train_end_date].copy()
    
    # Validation set: train_end_date < dates <= validate_end_date
    validate_df = df_sorted[
        (df_sorted["date"] > train_end_date) & (df_sorted["date"] <= validate_end_date)
    ].copy()
    
    # Test set: dates > validate_end_date
    test_df = df_sorted[df_sorted["date"] > validate_end_date].copy()
    
    # Log split statistics
    train_pct = (len(train_df) / len(df_sorted)) * 100
    validate_pct = (len(validate_df) / len(df_sorted)) * 100
    test_pct = (len(test_df) / len(df_sorted)) * 100
    
    logger.info("\nSplit Statistics:")
    logger.info(f"Training set:   {len(train_df):,} rows ({train_pct:.2f}% of rows)")
    logger.info(f"Validation set: {len(validate_df):,} rows ({validate_pct:.2f}% of rows)")
    logger.info(f"Test set:       {len(test_df):,} rows ({test_pct:.2f}% of rows)")
    logger.info(f"Total:          {len(df_sorted):,} rows")
    
    # Verify date ranges
    logger.info("\nDate Range Verification:")
    logger.info(f"Train:   {train_df['date'].min().date()} to {train_df['date'].max().date()}")
    logger.info(f"Validate: {validate_df['date'].min().date()} to {validate_df['date'].max().date()}")
    logger.info(f"Test:    {test_df['date'].min().date()} to {test_df['date'].max().date()}")
    
    # Verify no overlap
    assert train_df["date"].max() <= train_end_date, "Train set exceeds boundary"
    assert validate_df["date"].min() > train_end_date, "Validation set overlaps with train"
    assert validate_df["date"].max() <= validate_end_date, "Validation set exceeds boundary"
    assert test_df["date"].min() > validate_end_date, "Test set overlaps with validation"
    assert test_df["date"].max() <= max_date, "Test set exceeds boundary"
    
    logger.info("Split validation passed: no overlaps detected")
    
    return train_df, validate_df, test_df


def save_splits(
    train_df: pd.DataFrame,
    validate_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Save the three splits as separate CSV files."""
    logger.info("Saving splits to CSV files...")
    
    # Ensure output directory exists
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    
    # Save each split
    train_path = DATA_PROCESSED / "train.csv"
    validate_path = DATA_PROCESSED / "validate.csv"
    test_path = DATA_PROCESSED / "test.csv"
    
    train_df.to_csv(train_path, index=False)
    logger.info(f"Saved training set to {train_path}")
    
    validate_df.to_csv(validate_path, index=False)
    logger.info(f"Saved validation set to {validate_path}")
    
    test_df.to_csv(test_path, index=False)
    logger.info(f"Saved test set to {test_path}")
    
    # Log file sizes
    train_size = train_path.stat().st_size / (1024 * 1024)  # MB
    validate_size = validate_path.stat().st_size / (1024 * 1024)
    test_size = test_path.stat().st_size / (1024 * 1024)
    
    logger.info(f"\nFile sizes:")
    logger.info(f"train.csv:    {train_size:.2f} MB")
    logger.info(f"validate.csv: {validate_size:.2f} MB")
    logger.info(f"test.csv:     {test_size:.2f} MB")


def main():
    """Main execution function."""
    logger.info("Starting time-based data splitting...")
    
    try:
        # Load cleaned data
        df = load_cleaned_data()
        
        # Create time-based splits
        train_df, validate_df, test_df = create_time_based_splits(df)
        
        # Save splits
        save_splits(train_df, validate_df, test_df)
        
        logger.info("\nTime-based splitting completed successfully!")
        logger.info("Next step: Run src/automl/run_h2o_automl.py on the training set")
        
    except Exception as e:
        logger.error(f"Error in data splitting: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()


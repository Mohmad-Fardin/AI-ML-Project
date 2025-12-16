"""
Data preparation script for Favorita store sales dataset.

This script:
1. Loads train.csv, stores.csv, oil.csv, and holidays_events.csv
2. Merges all datasets with proper handling of holidays and oil prices
3. Cleans missing values, outliers, and data entry errors
4. Encodes categorical variables
5. Normalizes text fields
6. Saves cleaned dataset to data/processed/final_cleaned.csv
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all raw datasets."""
    logger.info("Loading raw datasets...")
    
    train_path = DATA_RAW / "train.csv"
    stores_path = DATA_RAW / "stores.csv"
    oil_path = DATA_RAW / "oil.csv"
    holidays_path = DATA_RAW / "holidays_events.csv"
    
    # Check if files exist
    for path in [train_path, stores_path, oil_path, holidays_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")
    
    train_df = pd.read_csv(train_path, parse_dates=["date"])
    stores_df = pd.read_csv(stores_path)
    oil_df = pd.read_csv(oil_path, parse_dates=["date"])
    holidays_df = pd.read_csv(holidays_path, parse_dates=["date"])
    
    logger.info(f"Loaded train: {len(train_df):,} rows")
    logger.info(f"Loaded stores: {len(stores_df)} stores")
    logger.info(f"Loaded oil: {len(oil_df)} dates")
    logger.info(f"Loaded holidays: {len(holidays_df)} events")
    
    return train_df, stores_df, oil_df, holidays_df


def clean_stores_data(stores_df: pd.DataFrame) -> pd.DataFrame:
    """Clean and normalize stores data."""
    logger.info("Cleaning stores data...")
    
    stores_clean = stores_df.copy()
    
    # Normalize text fields: strip whitespace, consistent casing
    text_cols = ["city", "state", "type"]
    for col in text_cols:
        if col in stores_clean.columns:
            stores_clean[col] = stores_clean[col].astype(str).str.strip().str.upper()
    
    # Ensure store_nbr is integer
    stores_clean["store_nbr"] = stores_clean["store_nbr"].astype(int)
    
    # Check for duplicates
    if stores_clean["store_nbr"].duplicated().any():
        logger.warning("Duplicate store numbers found, keeping first occurrence")
        stores_clean = stores_clean.drop_duplicates(subset=["store_nbr"], keep="first")
    
    return stores_clean


def clean_oil_data(oil_df: pd.DataFrame) -> pd.DataFrame:
    """Clean and interpolate oil price data."""
    logger.info("Cleaning oil price data...")
    
    oil_clean = oil_df.copy()
    
    # Sort by date
    oil_clean = oil_clean.sort_values("date").reset_index(drop=True)
    
    # Convert dcoilwtico to float, handling missing values
    oil_clean["dcoilwtico"] = pd.to_numeric(oil_clean["dcoilwtico"], errors="coerce")
    
    # Count missing values before interpolation
    missing_before = oil_clean["dcoilwtico"].isna().sum()
    logger.info(f"Missing oil prices before interpolation: {missing_before}")
    
    # Interpolate missing values using linear interpolation
    oil_clean["dcoilwtico"] = oil_clean["dcoilwtico"].interpolate(method="linear")
    
    # Forward fill any remaining leading NaNs
    oil_clean["dcoilwtico"] = oil_clean["dcoilwtico"].ffill()
    
    # Backward fill any remaining trailing NaNs
    oil_clean["dcoilwtico"] = oil_clean["dcoilwtico"].bfill()
    
    missing_after = oil_clean["dcoilwtico"].isna().sum()
    if missing_after > 0:
        logger.warning(f"Still {missing_after} missing oil prices after interpolation")
        # Fill with median as last resort
        median_price = oil_clean["dcoilwtico"].median()
        oil_clean["dcoilwtico"] = oil_clean["dcoilwtico"].fillna(median_price)
        logger.info(f"Filled remaining NaNs with median: {median_price:.2f}")
    
    return oil_clean


def clean_holidays_data(holidays_df: pd.DataFrame) -> pd.DataFrame:
    """Clean holidays data and handle transferred holidays."""
    logger.info("Cleaning holidays data...")
    
    holidays_clean = holidays_df.copy()
    
    # Normalize text fields
    text_cols = ["type", "locale", "locale_name", "description"]
    for col in text_cols:
        if col in holidays_clean.columns:
            holidays_clean[col] = (
                holidays_clean[col].astype(str).str.strip().str.upper()
            )
    
    # Handle transferred holidays: if transferred=True, exclude from holiday flag
    # We'll create a flag for non-transferred holidays only
    holidays_clean["is_holiday"] = ~holidays_clean["transferred"]
    
    # Create a simplified holiday indicator by date
    # For each date, mark if there's any non-transferred holiday
    holiday_dates = holidays_clean[holidays_clean["is_holiday"]]["date"].unique()
    
    # Create a simple date-level holiday indicator
    holiday_indicator = pd.DataFrame(
        {"date": holiday_dates, "is_holiday": True}
    ).drop_duplicates(subset=["date"])
    
    logger.info(f"Created holiday indicator for {len(holiday_indicator)} dates")
    
    return holiday_indicator


def clean_train_data(train_df: pd.DataFrame) -> pd.DataFrame:
    """Clean the main training dataset."""
    logger.info("Cleaning training data...")
    
    train_clean = train_df.copy()
    
    # Normalize text fields
    train_clean["family"] = train_clean["family"].astype(str).str.strip().str.upper()
    
    # Ensure correct data types
    train_clean["store_nbr"] = train_clean["store_nbr"].astype(int)
    train_clean["onpromotion"] = train_clean["onpromotion"].astype(int)
    train_clean["sales"] = pd.to_numeric(train_clean["sales"], errors="coerce")
    
    # Handle negative sales (data entry errors)
    negative_sales = (train_clean["sales"] < 0).sum()
    if negative_sales > 0:
        logger.warning(f"Found {negative_sales} rows with negative sales, setting to 0")
        train_clean.loc[train_clean["sales"] < 0, "sales"] = 0
    
    # Handle extreme outliers in sales (using IQR method)
    Q1 = train_clean["sales"].quantile(0.25)
    Q3 = train_clean["sales"].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 3 * IQR  # Using 3*IQR for less aggressive filtering
    upper_bound = Q3 + 3 * IQR
    
    outliers = ((train_clean["sales"] < lower_bound) | (train_clean["sales"] > upper_bound)).sum()
    if outliers > 0:
        logger.info(f"Found {outliers} potential outliers (outside 3*IQR)")
        # Cap outliers instead of removing (preserve data volume)
        train_clean.loc[train_clean["sales"] < lower_bound, "sales"] = lower_bound
        train_clean.loc[train_clean["sales"] > upper_bound, "sales"] = upper_bound
        logger.info(f"Capped outliers to bounds: [{lower_bound:.2f}, {upper_bound:.2f}]")
    
    # Check for missing values
    missing = train_clean.isnull().sum()
    if missing.sum() > 0:
        logger.warning(f"Missing values found:\n{missing[missing > 0]}")
        # Drop rows with missing critical fields
        train_clean = train_clean.dropna(subset=["date", "store_nbr", "family", "sales"])
        logger.info(f"After dropping rows with missing values: {len(train_clean):,} rows")
    
    return train_clean


def merge_datasets(
    train_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    oil_df: pd.DataFrame,
    holidays_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge all datasets together."""
    logger.info("Merging datasets...")
    
    merged = train_df.copy()
    
    # Merge stores data
    merged = merged.merge(stores_df, on="store_nbr", how="left")
    logger.info(f"After merging stores: {len(merged):,} rows")
    
    # Merge oil prices
    merged = merged.merge(oil_df[["date", "dcoilwtico"]], on="date", how="left")
    logger.info(f"After merging oil: {len(merged):,} rows")
    
    # Fill missing oil prices with forward/backward fill within each store
    merged["dcoilwtico"] = merged.groupby("store_nbr")["dcoilwtico"].transform(
        lambda x: x.ffill().bfill()
    )
    
    # If still missing, use overall median
    if merged["dcoilwtico"].isna().sum() > 0:
        median_oil = merged["dcoilwtico"].median()
        merged["dcoilwtico"] = merged["dcoilwtico"].fillna(median_oil)
        logger.info(f"Filled remaining missing oil prices with median: {median_oil:.2f}")
    
    # Merge holidays
    merged = merged.merge(holidays_df, on="date", how="left")
    merged["is_holiday"] = merged["is_holiday"].fillna(False).astype(bool)
    logger.info(f"After merging holidays: {len(merged):,} rows")
    
    return merged


def encode_categorical_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical variables into numeric form."""
    logger.info("Encoding categorical variables...")
    
    encoded = df.copy()
    
    # Extract date features
    encoded["year"] = encoded["date"].dt.year
    encoded["month"] = encoded["date"].dt.month
    encoded["day"] = encoded["date"].dt.day
    encoded["dayofweek"] = encoded["date"].dt.dayofweek
    encoded["dayofyear"] = encoded["date"].dt.dayofyear
    encoded["week"] = encoded["date"].dt.isocalendar().week
    encoded["quarter"] = encoded["date"].dt.quarter
    
    # Label encode categorical variables
    from sklearn.preprocessing import LabelEncoder
    
    categorical_cols = ["family", "city", "state", "type"]
    label_encoders = {}
    
    for col in categorical_cols:
        if col in encoded.columns:
            le = LabelEncoder()
            encoded[f"{col}_encoded"] = le.fit_transform(encoded[col].astype(str))
            label_encoders[col] = le
            logger.info(f"Encoded {col}: {len(le.classes_)} unique values")
    
    # Keep original categorical columns for reference, but model will use encoded versions
    logger.info("Categorical encoding complete")
    
    return encoded


def main():
    """Main execution function."""
    logger.info("Starting data preparation pipeline...")
    
    # Create output directory
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    
    try:
        # Load datasets
        train_df, stores_df, oil_df, holidays_df = load_datasets()
        
        # Clean each dataset
        stores_clean = clean_stores_data(stores_df)
        oil_clean = clean_oil_data(oil_df)
        holidays_clean = clean_holidays_data(holidays_df)
        train_clean = clean_train_data(train_df)
        
        # Merge datasets
        merged_df = merge_datasets(train_clean, stores_clean, oil_clean, holidays_clean)
        
        # Encode categorical variables
        final_df = encode_categorical_variables(merged_df)
        
        # Sort by date for time-based splitting
        final_df = final_df.sort_values("date").reset_index(drop=True)
        
        # Save cleaned dataset
        output_path = DATA_PROCESSED / "final_cleaned.csv"
        final_df.to_csv(output_path, index=False)
        
        logger.info(f"Saved cleaned dataset to {output_path}")
        logger.info(f"Final dataset shape: {final_df.shape}")
        logger.info(f"Date range: {final_df['date'].min()} to {final_df['date'].max()}")
        logger.info(f"Columns: {list(final_df.columns)}")
        
        # Summary statistics
        logger.info("\nDataset Summary:")
        logger.info(f"Total rows: {len(final_df):,}")
        logger.info(f"Unique stores: {final_df['store_nbr'].nunique()}")
        logger.info(f"Unique families: {final_df['family'].nunique()}")
        logger.info(f"Date range: {final_df['date'].min()} to {final_df['date'].max()}")
        logger.info(f"Sales statistics:")
        logger.info(f"  Mean: {final_df['sales'].mean():.2f}")
        logger.info(f"  Median: {final_df['sales'].median():.2f}")
        logger.info(f"  Std: {final_df['sales'].std():.2f}")
        logger.info(f"  Min: {final_df['sales'].min():.2f}")
        logger.info(f"  Max: {final_df['sales'].max():.2f}")
        
        logger.info("Data preparation completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in data preparation: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()


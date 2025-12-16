"""
FastAPI application for serving ML models.

Provides three endpoints:
- /predict_model1: XGBoost model predictions
- /predict_model2: Random Forest model predictions
- /predict_model3: Gradient Boosting model predictions

Each endpoint accepts single records or batches and returns predictions
with metadata (model name, version, timestamp).
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Union

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.parent

# MLflow configuration
MLFLOW_EXPERIMENT_NAME = "favorita-store-sales-regression"
MODEL_NAMES = {
    "model1": "xgb-regressor",
    "model2": "random-forest-regressor",
    "model3": "gradient-boosting-regressor",
}

# Initialize FastAPI app
app = FastAPI(
    title="Favorita Store Sales Prediction API",
    description="ML model serving API for store sales forecasting",
    version="1.0.0",
)

# Global model cache
model_cache: dict[str, Any] = {}


class PredictionRequest(BaseModel):
    """Single prediction request model."""
    
    date: str = Field(..., description="Date in YYYY-MM-DD format")
    store_nbr: int = Field(..., description="Store number", ge=1)
    family: str = Field(..., description="Product family")
    onpromotion: int = Field(..., description="On promotion flag (0 or 1)", ge=0, le=1)
    city: str = Field(..., description="City name")
    state: str = Field(..., description="State name")
    type: str = Field(..., description="Store type")
    cluster: int = Field(..., description="Store cluster", ge=1)
    dcoilwtico: Optional[float] = Field(None, description="Oil price")
    is_holiday: bool = Field(False, description="Is holiday flag")
    
    @field_validator("date")
    @classmethod
    def validate_date(cls, v: str) -> str:
        """Validate date format."""
        try:
            datetime.strptime(v, "%Y-%m-%d")
        except ValueError:
            raise ValueError("Date must be in YYYY-MM-DD format")
        return v


class BatchPredictionRequest(BaseModel):
    """Batch prediction request model."""
    
    records: List[PredictionRequest] = Field(..., description="List of prediction records")


class PredictionResponse(BaseModel):
    """Prediction response model."""
    
    prediction: Union[float, List[float]] = Field(..., description="Predicted sales value(s)")
    model_name: str = Field(..., description="Model name")
    model_version: Optional[str] = Field(None, description="Model version")
    timestamp: str = Field(..., description="Prediction timestamp")


def load_model_from_mlflow(model_name: str) -> Any:
    """
    Load model from MLflow Model Registry.
    
    Args:
        model_name: Name of the model in MLflow registry
        
    Returns:
        Loaded MLflow model
    """
    if model_name in model_cache:
        logger.info(f"Using cached model: {model_name}")
        return model_cache[model_name]
    
    try:
        logger.info(f"Loading model '{model_name}' from MLflow...")
        
        # Try to load the latest version from registry
        model_uri = f"models:/{model_name}/latest"
        model = mlflow.pyfunc.load_model(model_uri)
        
        # Cache the model
        model_cache[model_name] = model
        
        logger.info(f"Successfully loaded model: {model_name}")
        return model
        
    except Exception as e:
        logger.error(f"Error loading model '{model_name}': {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load model '{model_name}': {str(e)}",
        )


def prepare_features(request: Union[PredictionRequest, List[PredictionRequest]]) -> pd.DataFrame:
    """
    Prepare features DataFrame from request(s).
    
    Args:
        request: Single or list of prediction requests
        
    Returns:
        Features DataFrame
    """
    if isinstance(request, list):
        records = [r.model_dump() for r in request]
    else:
        records = [request.model_dump()]
    
    df = pd.DataFrame(records)
    
    # Parse date and extract features
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["dayofweek"] = df["date"].dt.dayofweek
    df["dayofyear"] = df["date"].dt.dayofyear
    df["week"] = df["date"].dt.isocalendar().week
    df["quarter"] = df["date"].dt.quarter
    
    # Encode categorical variables (using label encoders from training)
    # Note: In production, you'd load saved encoders. For now, we'll use simple encoding.
    from sklearn.preprocessing import LabelEncoder
    
    categorical_cols = ["family", "city", "state", "type"]
    for col in categorical_cols:
        if col in df.columns:
            # Create a simple hash-based encoding (in production, use saved encoders)
            le = LabelEncoder()
            # Fit on the unique values (in production, use pre-fitted encoder)
            unique_vals = df[col].unique()
            le.fit(unique_vals)
            df[f"{col}_encoded"] = le.transform(df[col])
    
    # Select feature columns (matching training data)
    feature_cols = [
        "store_nbr",
        "onpromotion",
        "cluster",
        "dcoilwtico",
        "is_holiday",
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
    
    # Ensure all feature columns exist
    for col in feature_cols:
        if col not in df.columns:
            if col == "dcoilwtico":
                df[col] = df.get(col, 50.0)  # Default oil price
            else:
                df[col] = 0
    
    # Select only feature columns
    X = df[feature_cols].copy()
    
    # Fill any missing values
    X = X.fillna(X.median() if len(X) > 0 else 0)
    
    return X


def get_model_info(model_name: str) -> dict[str, Optional[str]]:
    """Get model version information from MLflow."""
    try:
        client = mlflow.tracking.MlflowClient()
        # Use search_model_versions instead of deprecated get_latest_versions
        versions = client.search_model_versions(f"name='{model_name}'", order_by=["version_number DESC"], max_results=1)
        if versions:
            return {
                "model_name": model_name,
                "model_version": str(versions[0].version),  # Convert to string
            }
    except Exception as e:
        logger.warning(f"Could not retrieve model version info: {e}")
    
    return {
        "model_name": model_name,
        "model_version": None,
    }


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Favorita Store Sales Prediction API",
        "endpoints": {
            "model1": "/predict_model1",
            "model2": "/predict_model2",
            "model3": "/predict_model3",
        },
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


@app.post("/predict_model1", response_model=PredictionResponse)
async def predict_model1(request: Union[PredictionRequest, BatchPredictionRequest]):
    """Predict using XGBoost model (Model 1)."""
    # Handle both single and batch requests
    if isinstance(request, BatchPredictionRequest):
        records = request.records
    else:
        records = [request]
    
    # Load model
    model = load_model_from_mlflow(MODEL_NAMES["model1"])
    
    # Prepare features
    X = prepare_features(records)
    
    # Make predictions
    predictions = model.predict(X)
    
    # Get model info
    model_info = get_model_info(MODEL_NAMES["model1"])
    
    # Format response
    if len(predictions) == 1:
        prediction = float(predictions[0])
    else:
        prediction = [float(p) for p in predictions]
    
    return PredictionResponse(
        prediction=prediction,
        model_name=model_info["model_name"],
        model_version=model_info["model_version"],
        timestamp=datetime.now().isoformat(),
    )


@app.post("/predict_model2", response_model=PredictionResponse)
async def predict_model2(request: Union[PredictionRequest, BatchPredictionRequest]):
    """Predict using Random Forest model (Model 2)."""
    # Handle both single and batch requests
    if isinstance(request, BatchPredictionRequest):
        records = request.records
    else:
        records = [request]
    
    # Load model
    model = load_model_from_mlflow(MODEL_NAMES["model2"])
    
    # Prepare features
    X = prepare_features(records)
    
    # Make predictions
    predictions = model.predict(X)
    
    # Get model info
    model_info = get_model_info(MODEL_NAMES["model2"])
    
    # Format response
    if len(predictions) == 1:
        prediction = float(predictions[0])
    else:
        prediction = [float(p) for p in predictions]
    
    return PredictionResponse(
        prediction=prediction,
        model_name=model_info["model_name"],
        model_version=model_info["model_version"],
        timestamp=datetime.now().isoformat(),
    )


@app.post("/predict_model3", response_model=PredictionResponse)
async def predict_model3(request: Union[PredictionRequest, BatchPredictionRequest]):
    """Predict using Gradient Boosting model (Model 3)."""
    # Handle both single and batch requests
    if isinstance(request, BatchPredictionRequest):
        records = request.records
    else:
        records = [request]
    
    # Load model
    model = load_model_from_mlflow(MODEL_NAMES["model3"])
    
    # Prepare features
    X = prepare_features(records)
    
    # Make predictions
    predictions = model.predict(X)
    
    # Get model info
    model_info = get_model_info(MODEL_NAMES["model3"])
    
    # Format response
    if len(predictions) == 1:
        prediction = float(predictions[0])
    else:
        prediction = [float(p) for p in predictions]
    
    return PredictionResponse(
        prediction=prediction,
        model_name=model_info["model_name"],
        model_version=model_info["model_version"],
        timestamp=datetime.now().isoformat(),
    )


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(app, host="0.0.0.0", port=8000)


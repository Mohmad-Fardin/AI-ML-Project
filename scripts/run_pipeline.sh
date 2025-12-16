#!/bin/bash
# Run the complete MLOps pipeline

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

# Activate virtual environment if it exists
if [ -d ".venv" ]; then
    source .venv/bin/activate
fi

echo "=========================================="
echo "Running Favorita Store Sales MLOps Pipeline"
echo "=========================================="
echo ""

# Step 1: Data Preparation
echo "Step 1: Data Preparation..."
python src/data_preparation/make_dataset.py
if [ $? -ne 0 ]; then
    echo "Error in data preparation. Exiting."
    exit 1
fi
echo ""

# Step 2: Data Splitting
echo "Step 2: Time-Based Data Splitting..."
python src/splitting/create_splits.py
if [ $? -ne 0 ]; then
    echo "Error in data splitting. Exiting."
    exit 1
fi
echo ""

# Step 3: H2O AutoML Analysis
echo "Step 3: H2O AutoML Analysis..."
python src/automl/run_h2o_automl.py
if [ $? -ne 0 ]; then
    echo "Error in AutoML analysis. Exiting."
    exit 1
fi
echo ""

# Step 4: Model Training
echo "Step 4: Training Model 1 (XGBoost)..."
python src/training/train_model1.py
if [ $? -ne 0 ]; then
    echo "Error training model 1. Continuing..."
fi
echo ""

echo "Step 4: Training Model 2 (Random Forest)..."
python src/training/train_model2.py
if [ $? -ne 0 ]; then
    echo "Error training model 2. Continuing..."
fi
echo ""

echo "Step 4: Training Model 3 (Gradient Boosting)..."
python src/training/train_model3.py
if [ $? -ne 0 ]; then
    echo "Error training model 3. Continuing..."
fi
echo ""

# Step 5: Drift Analysis
echo "Step 5: Model Drift Analysis..."
python src/drift/analyze_drift.py
if [ $? -ne 0 ]; then
    echo "Error in drift analysis. Continuing..."
fi
echo ""

echo "=========================================="
echo "Pipeline completed!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Review MLflow UI for model comparison"
echo "2. Start API server: ./scripts/start_api.sh"
echo "3. Review drift analysis reports in results/"


#!/bin/bash
# Setup symbolic links to dataset files

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_RAW="$PROJECT_ROOT/data/raw"
DATASET_DIR="$PROJECT_ROOT/store-sales-time-series-forecasting"

echo "Setting up data symbolic links..."

# Create data/raw directory if it doesn't exist
mkdir -p "$DATA_RAW"

# Create symbolic links
if [ -f "$DATASET_DIR/train.csv" ]; then
    ln -sf "$DATASET_DIR/train.csv" "$DATA_RAW/train.csv"
    echo "[SUCCESS] Linked train.csv"
else
    echo "[ERROR] train.csv not found in $DATASET_DIR"
fi

if [ -f "$DATASET_DIR/stores.csv" ]; then
    ln -sf "$DATASET_DIR/stores.csv" "$DATA_RAW/stores.csv"
    echo "[SUCCESS] Linked stores.csv"
else
    echo "[ERROR] stores.csv not found in $DATASET_DIR"
fi

if [ -f "$DATASET_DIR/oil.csv" ]; then
    ln -sf "$DATASET_DIR/oil.csv" "$DATA_RAW/oil.csv"
    echo "[SUCCESS] Linked oil.csv"
else
    echo "[ERROR] oil.csv not found in $DATASET_DIR"
fi

if [ -f "$DATASET_DIR/holidays_events.csv" ]; then
    ln -sf "$DATASET_DIR/holidays_events.csv" "$DATA_RAW/holidays_events.csv"
    echo "[SUCCESS] Linked holidays_events.csv"
else
    echo "[ERROR] holidays_events.csv not found in $DATASET_DIR"
fi

echo "Data links setup complete!"


#!/usr/bin/env python3
"""
Example API client for testing the FastAPI prediction endpoints.

This script demonstrates how to make requests to the prediction API
for both single predictions and batch predictions.
"""

import json
import sys
from pathlib import Path

import requests

# API base URL
API_BASE_URL = "http://localhost:8000"


def test_single_prediction(model_name: str = "model1"):
    """Test single prediction endpoint."""
    print(f"\n{'='*60}")
    print(f"Testing Single Prediction - {model_name}")
    print(f"{'='*60}")
    
    endpoint = f"{API_BASE_URL}/predict_{model_name}"
    
    # Example single prediction request
    payload = {
        "date": "2017-08-15",
        "store_nbr": 1,
        "family": "AUTOMOTIVE",
        "onpromotion": 0,
        "city": "Quito",
        "state": "Pichincha",
        "type": "D",
        "cluster": 13,
        "dcoilwtico": 50.5,
        "is_holiday": False,
    }
    
    print(f"\nRequest URL: {endpoint}")
    print(f"Request Payload:\n{json.dumps(payload, indent=2)}")
    
    try:
        response = requests.post(endpoint, json=payload, timeout=10)
        response.raise_for_status()
        
        result = response.json()
        print(f"\nResponse:\n{json.dumps(result, indent=2)}")
        print(f"\n[SUCCESS] Prediction successful!")
        print(f"  Predicted Sales: {result['prediction']}")
        print(f"  Model: {result['model_name']}")
        print(f"  Version: {result['model_version']}")
        print(f"  Timestamp: {result['timestamp']}")
        
        return True
        
    except requests.exceptions.RequestException as e:
        print(f"\n[ERROR] Request failed: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"  Status Code: {e.response.status_code}")
            print(f"  Response: {e.response.text}")
        return False


def test_batch_prediction(model_name: str = "model1"):
    """Test batch prediction endpoint."""
    print(f"\n{'='*60}")
    print(f"Testing Batch Prediction - {model_name}")
    print(f"{'='*60}")
    
    endpoint = f"{API_BASE_URL}/predict_{model_name}"
    
    # Example batch prediction request
    payload = {
        "records": [
            {
                "date": "2017-08-15",
                "store_nbr": 1,
                "family": "AUTOMOTIVE",
                "onpromotion": 0,
                "city": "Quito",
                "state": "Pichincha",
                "type": "D",
                "cluster": 13,
                "dcoilwtico": 50.5,
                "is_holiday": False,
            },
            {
                "date": "2017-08-16",
                "store_nbr": 2,
                "family": "BEVERAGES",
                "onpromotion": 1,
                "city": "Quito",
                "state": "Pichincha",
                "type": "D",
                "cluster": 13,
                "dcoilwtico": 50.6,
                "is_holiday": False,
            },
            {
                "date": "2017-08-17",
                "store_nbr": 3,
                "family": "BEAUTY",
                "onpromotion": 0,
                "city": "Guayaquil",
                "state": "Guayas",
                "type": "C",
                "cluster": 8,
                "dcoilwtico": 50.7,
                "is_holiday": False,
            },
        ]
    }
    
    print(f"\nRequest URL: {endpoint}")
    print(f"Request Payload: {len(payload['records'])} records")
    
    try:
        response = requests.post(endpoint, json=payload, timeout=30)
        response.raise_for_status()
        
        result = response.json()
        print(f"\nResponse:\n{json.dumps(result, indent=2)}")
        print(f"\n[SUCCESS] Batch prediction successful!")
        print(f"  Number of predictions: {len(result['prediction'])}")
        print(f"  Model: {result['model_name']}")
        print(f"  Version: {result['model_version']}")
        
        return True
        
    except requests.exceptions.RequestException as e:
        print(f"\n[ERROR] Request failed: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"  Status Code: {e.response.status_code}")
            print(f"  Response: {e.response.text}")
        return False


def test_health_check():
    """Test health check endpoint."""
    print(f"\n{'='*60}")
    print("Testing Health Check")
    print(f"{'='*60}")
    
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        response.raise_for_status()
        result = response.json()
        print(f"\n[SUCCESS] Health check passed!")
        print(f"  Status: {result['status']}")
        print(f"  Timestamp: {result['timestamp']}")
        return True
    except requests.exceptions.RequestException as e:
        print(f"\n[ERROR] Health check failed: {e}")
        return False


def main():
    """Run all API tests."""
    print("\n" + "="*60)
    print("FastAPI Client Test Suite")
    print("="*60)
    print(f"\nAPI Base URL: {API_BASE_URL}")
    print("Make sure the API server is running: ./scripts/start_api.sh")
    
    # Test health check first
    if not test_health_check():
        print("\n[ERROR] API server is not responding. Please start the server first.")
        sys.exit(1)
    
    # Test all three models
    models = ["model1", "model2", "model3"]
    
    for model in models:
        # Test single prediction
        test_single_prediction(model)
        
        # Test batch prediction
        test_batch_prediction(model)
    
    print("\n" + "="*60)
    print("All tests completed!")
    print("="*60)


if __name__ == "__main__":
    main()


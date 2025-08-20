# House Price Prediction API

This is a FastAPI application that predicts house prices based on features like square footage, bedrooms, bathrooms, and age.

## Problem Description

The goal of this project is to create a machine learning model that can predict house prices based on key features and serve this model through a REST API using FastAPI.

## Model Choice

I used a RandomForestRegressor for this task because:
- It handles non-linear relationships well
- It's robust to outliers
- It provides good performance without extensive hyperparameter tuning

## API Endpoints

1. `GET /` - Health check endpoint
2. `POST /predict` - Main prediction endpoint
3. `GET /model-info` - Returns information about the model

## Usage Examples

### Health Check
```bash
curl -X GET "http://localhost:8000/"

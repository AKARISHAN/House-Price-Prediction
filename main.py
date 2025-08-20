from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
from typing import Optional

# Load the trained model
try:
    model = joblib.load("house_price_model.pkl")
except FileNotFoundError:
    raise RuntimeError("Model file not found. Please make sure 'house_price_model.pkl' is in the same directory.")

app = FastAPI(title="House Price Prediction API", 
              description="API for predicting house prices based on features like square footage, bedrooms, etc.")

# Define input schema
class HouseFeatures(BaseModel):
    square_footage: int
    bedrooms: int
    bathrooms: int
    age: int

class PredictionOutput(BaseModel):
    prediction: float
    confidence: Optional[float] = None

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "House Price Prediction API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: HouseFeatures):
    try:
        # Convert input to model format
        features = np.array([[input_data.square_footage, 
                             input_data.bedrooms, 
                             input_data.bathrooms, 
                             input_data.age]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        return PredictionOutput(prediction=prediction)
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model_type": "RandomForestRegressor",
        "problem_type": "regression",
        "features": ["square_footage", "bedrooms", "bathrooms", "age"],
        "target": "price"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

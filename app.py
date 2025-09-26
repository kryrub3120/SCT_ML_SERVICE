from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import numpy as np
from model import SportPredictorMLP

# Initialize FastAPI app
app = FastAPI(
    title="SCT ML Prediction Service",
    description="ML microservice for SCT providing prediction endpoints",
    version="1.0.0"
)

# Input data schema
class InputData(BaseModel):
    features: List[float]

# Response schema
class PredictionResponse(BaseModel):
    prediction: float

# Global model variable
model = None

def initialize_model():
    """Initialize the SportPredictor MLP model"""
    global model
    try:
        model = SportPredictorMLP()
        print("SportPredictor MLP model initialized successfully")
    except Exception as e:
        print(f"Error initializing model: {e}")
        raise e

# Initialize model on startup
@app.on_event("startup")
async def startup_event():
    initialize_model()

@app.get("/")
async def root():
    """Health check endpoint"""
    return {"message": "SCT ML Prediction Service is running", "status": "healthy"}

@app.get("/health")
async def health():
    """Detailed health check"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "service": "SCT ML Prediction Service"
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(data: InputData):
    """
    Make predictions using the SportPredictor MLP model
    
    Args:
        data: InputData containing features list (14 features expected)
        
    Returns:
        PredictionResponse with prediction value
    """
    try:
        if model is None:
            raise HTTPException(status_code=500, detail="Model not loaded")
        
        # Validate input features count
        if len(data.features) != 14:
            raise HTTPException(
                status_code=400, 
                detail=f"Expected 14 features, got {len(data.features)}"
            )
        
        # Make prediction using SportPredictorMLP
        prediction = model.predict(data.features)
        
        return PredictionResponse(prediction=prediction)
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid input data: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/model/info")
async def model_info():
    """Get information about the current model"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return model.get_model_info()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

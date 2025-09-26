from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import joblib
import os
from sklearn.dummy import DummyRegressor
import numpy as np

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

def load_or_create_model():
    """Load existing model or create a new dummy model"""
    global model
    model_path = "model.pkl"
    
    if os.path.exists(model_path):
        try:
            model = joblib.load(model_path)
            print(f"Loaded existing model from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            create_dummy_model()
    else:
        create_dummy_model()

def create_dummy_model():
    """Create and save a dummy regression model"""
    global model
    
    # Create dummy regressor
    model = DummyRegressor(strategy="mean")
    
    # Fit with some dummy data (required for DummyRegressor)
    X_dummy = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    y_dummy = np.array([10, 20, 30])
    model.fit(X_dummy, y_dummy)
    
    # Save the model
    joblib.dump(model, "model.pkl")
    print("Created and saved new dummy model")

# Initialize model on startup
@app.on_event("startup")
async def startup_event():
    load_or_create_model()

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
    Make predictions using the loaded ML model
    
    Args:
        data: InputData containing features list
        
    Returns:
        PredictionResponse with prediction value
    """
    try:
        if model is None:
            raise HTTPException(status_code=500, detail="Model not loaded")
        
        # Convert features to numpy array and reshape for prediction
        features_array = np.array(data.features).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(features_array)[0]
        
        return PredictionResponse(prediction=float(prediction))
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid input data: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/model/info")
async def model_info():
    """Get information about the current model"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return {
        "model_type": type(model).__name__,
        "model_strategy": getattr(model, 'strategy', 'N/A'),
        "is_fitted": hasattr(model, 'constant_') or hasattr(model, 'classes_')
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

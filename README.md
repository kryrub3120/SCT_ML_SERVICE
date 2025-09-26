# SCT ML Prediction Service

A FastAPI-based microservice for ML predictions in the SCT (Sports Club Tracking) system.

## Features

- FastAPI framework with automatic API documentation
- Pydantic data validation
- Dummy ML model using scikit-learn (placeholder for real model)
- Docker containerization
- Health check endpoints
- Model management capabilities

## Project Structure

```
ml_service/
├── app.py              # Main FastAPI application
├── requirements.txt    # Python dependencies
├── Dockerfile         # Docker configuration
├── .gitignore        # Git ignore rules
├── README.md         # This file
└── model.pkl         # ML model (auto-generated)
```

## Quick Start

### Local Development

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Run the service:**
```bash
uvicorn app:app --reload --port 8000
```

3. **Access the API:**
- API Documentation: http://localhost:8000/docs
- Health Check: http://localhost:8000/health
- Root Endpoint: http://localhost:8000/

### Docker Deployment

1. **Build the Docker image:**
```bash
docker build -t ml_service .
```

2. **Run the container:**
```bash
docker run -p 8000:8000 ml_service
```

3. **Verify the service:**
```bash
curl http://localhost:8000/health
```

## API Endpoints

### `GET /`
Root endpoint for basic health check.

**Response:**
```json
{
  "message": "SCT ML Prediction Service is running",
  "status": "healthy"
}
```

### `GET /health`
Detailed health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "service": "SCT ML Prediction Service"
}
```

### `POST /predict`
Main prediction endpoint.

**Request:**
```json
{
  "features": [1.2, 3.4, 5.6]
}
```

**Response:**
```json
{
  "prediction": 20.0
}
```

### `GET /model/info`
Get information about the current model.

**Response:**
```json
{
  "model_type": "DummyRegressor",
  "model_strategy": "mean",
  "is_fitted": true
}
```

## Testing the API

### Using curl

```bash
# Health check
curl http://localhost:8000/health

# Make a prediction
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"features": [1.2, 3.4, 5.6]}'

# Get model info
curl http://localhost:8000/model/info
```

### Using Python requests

```python
import requests

# Health check
response = requests.get("http://localhost:8000/health")
print(response.json())

# Make prediction
data = {"features": [1.2, 3.4, 5.6]}
response = requests.post("http://localhost:8000/predict", json=data)
print(response.json())
```

## Model Management

The service automatically:
- Creates a dummy model on first startup if no model exists
- Saves the model as `model.pkl`
- Loads existing models on subsequent startups

To replace with a real model:
1. Train your model using scikit-learn or compatible framework
2. Save it using `joblib.dump(model, "model.pkl")`
3. Restart the service

## Development

### Adding New Features

The codebase is structured for easy extension:
- `InputData` and `PredictionResponse` models can be modified for different data schemas
- Additional endpoints can be added following FastAPI patterns
- Model loading logic can be extended for different model types

### Environment Variables

Future environment variables can be added for:
- Model paths
- Database connections
- External service URLs
- Logging levels

## Integration with SCT Backend

This service is designed to integrate with the SCT backend via HTTP requests:

```javascript
// Example integration
const mlServiceUrl = 'http://localhost:8000';

async function getPrediction(features) {
  const response = await axios.post(`${mlServiceUrl}/predict`, {
    features: features
  });
  return response.data.prediction;
}
```

## Next Steps

1. **Replace Dummy Model**: Integrate trained ML model for actual predictions
2. **Add Authentication**: Implement API key or JWT-based authentication
3. **Add Logging**: Comprehensive logging for monitoring and debugging
4. **Add Metrics**: Prometheus metrics for monitoring
5. **Add Batch Predictions**: Endpoint for processing multiple predictions
6. **Model Versioning**: Support for multiple model versions

## Requirements

- Python 3.11+
- FastAPI 0.104+
- scikit-learn 1.3+
- Docker (for containerization)

## License

Part of the SCT (Sports Club Tracking) system.

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import os
from typing import Optional

# Initialize FastAPI app
app = FastAPI(
    title="House Price Prediction API",
    description="AI-powered API for predicting house prices based on property features",
    version="1.0.0"
)

# Load the trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "house_price_model.pkl")
try:
    model = joblib.load(MODEL_PATH)
    print(f"✅ Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# Define request schema
class PropertyFeatures(BaseModel):
    Location: str = Field(..., description="Property location (e.g., CityA, CityB, CityC, CityD)")
    Size: float = Field(..., ge=800, le=4000, description="Property size in square feet")
    Bedrooms: int = Field(..., ge=1, le=5, description="Number of bedrooms")
    Bathrooms: int = Field(..., ge=1, le=3, description="Number of bathrooms")
    Year_Built: int = Field(..., ge=1900, le=2024, description="Year property was built")
    Condition: str = Field(..., description="Property condition (Fair, Good, New, Renovated)")
    Type: str = Field(..., description="Property type (Single Family, Townhouse, Condominium)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "Location": "CityA",
                "Size": 2500,
                "Bedrooms": 3,
                "Bathrooms": 2,
                "Year_Built": 2000,
                "Condition": "Good",
                "Type": "Single Family"
            }
        }

# Define response schema
class PredictionResponse(BaseModel):
    predicted_price: float = Field(..., description="Predicted house price in USD")
    property_features: dict = Field(..., description="Input features used for prediction")
    
@app.get("/")
def root():
    """Health check endpoint"""
    return {
        "status": "active",
        "message": "House Price Prediction API is running",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict (POST)",
            "health": "/health (GET)",
            "model_info": "/model-info (GET)"
        }
    }

@app.get("/health")
def health_check():
    """Check if model is loaded and API is ready"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "healthy",
        "model_loaded": True
    }

@app.get("/model-info")
def model_info():
    """Get information about the trained model"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": str(type(model).__name__),
        "features_required": [
            "Location", "Size", "Bedrooms", "Bathrooms", 
            "Year_Built", "Condition", "Type"
        ],
        "output": "Predicted house price in USD"
    }

@app.post("/predict", response_model=PredictionResponse)
def predict_price(property_data: PropertyFeatures):
    """
    Predict house price based on property features
    
    - **Location**: City where property is located
    - **Size**: Square footage of the property
    - **Bedrooms**: Number of bedrooms
    - **Bathrooms**: Number of bathrooms
    - **Year_Built**: Year the property was constructed
    - **Condition**: Current condition of the property
    - **Type**: Type of property (Single Family, Townhouse, etc.)
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert request data to DataFrame
        input_data = pd.DataFrame([property_data.dict()])
        
        # Feature engineering: Calculate Property_Age
        current_year = 2024  # You can use datetime.now().year for dynamic
        input_data['Property_Age'] = current_year - input_data['Year_Built']
        
        # Make prediction
        prediction = model.predict(input_data)
        predicted_price = float(prediction[0])
        
        # Return response
        return PredictionResponse(
            predicted_price=predicted_price,
            property_features=property_data.dict()
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Prediction failed: {str(e)}"
        )

@app.post("/predict-batch")
def predict_batch(properties: list[PropertyFeatures]):
    """Predict prices for multiple properties at once"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert all properties to DataFrame
        input_data = pd.DataFrame([prop.dict() for prop in properties])
        
        # Feature engineering: Calculate Property_Age
        current_year = 2024  # You can use datetime.now().year for dynamic
        input_data['Property_Age'] = current_year - input_data['Year_Built']
        
        # Make predictions
        predictions = model.predict(input_data)
        
        # Return results
        results = []
        for i, (prop, pred) in enumerate(zip(properties, predictions)):
            results.append({
                "property_id": i + 1,
                "predicted_price": float(pred),
                "features": prop.dict()
            })
        
        return {
            "total_properties": len(results),
            "predictions": results
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Batch prediction failed: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

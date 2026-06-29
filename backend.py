from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
import os

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="A modern FastAPI backend to detect fraudulent credit card transactions using Machine Learning.",
    version="1.0.0"
)

current_dir = os.path.dirname(os.path.abspath(__file__))

# Load the trained model and scaler
try:
    model = joblib.load(os.path.join(current_dir, 'random_forest_model.pkl'))
    scaler = joblib.load(os.path.join(current_dir, 'scaler.pkl'))
    print("🚀 Model and Scaler loaded successfully!")
except Exception as e:
    print(f"⚠️ Error loading models: {e}. Please run train.py first!")

class TransactionInput(BaseModel):
    Time: float = Field(..., description="Seconds elapsed since the first transaction")
    Amount: float = Field(..., description="Transaction amount")
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float; V8: float
    V9: float; V10: float; V11: float; V12: float; V13: float; V14: float; V15: float; V16: float
    V17: float; V18: float; V19: float; V20: float; V21: float; V22: float; V23: float; V24: float
    V25: float; V26: float; V27: float; V28: float

    class Config:
        schema_extra = {
            "example": {
                "Time": 0.0, "Amount": 99.99,
                "V1": -1.35, "V2": -0.07, "V3": 2.53, "V4": 1.37, "V5": -0.33, "V6": 0.46, "V7": 0.23, "V8": 0.09,
                "V9": 0.36, "V10": 0.09, "V11": -0.55, "V12": -0.61, "V13": -0.99, "V14": -0.31, "V15": 1.46, "V16": -0.47,
                "V17": 0.11, "V18": -0.12, "V19": 0.41, "V20": 0.25, "V21": -0.01, "V22": 0.27, "V23": -0.11, "V24": 0.66,
                "V25": 0.12, "V26": -0.18, "V27": 0.06, "V28": 0.14
            }
        }

@app.get("/")
def home():
    return {
        "status": "Online",
        "message": "Welcome to Credit Card Fraud Detection API",
        "docs_url": "Go to /docs for the interactive testing interface"
    }

@app.post("/predict")
def predict_fraud(data: TransactionInput):
    try:
        input_dict = data.dict()
        
        # Amount aur Time dono ko alag se scale karenge reshape kar ke
        scaled_amount = scaler.transform(np.array([[input_dict['Amount']]]))[0][0]
        scaled_time = scaler.transform(np.array([[input_dict['Time']]]))[0][0]

        # V1 se V28 features collect karein
        v_features = [input_dict[f'V{i}'] for i in range(1, 29)]
        
        # Sahi order (V1-V28, scaled_amount, scaled_time)
        features = v_features + [scaled_amount, scaled_time]
        features_array = np.array([features])
        
        prediction = model.predict(features_array)[0]
        probability = model.predict_proba(features_array)[0][1]
        
        return {
            "is_fraud": bool(prediction),
            "fraud_probability": round(float(probability) * 100, 2),
            "verdict": "🚨 FRAUDULENT TRANSACTION DETECTED!" if prediction == 1 else "✅ Normal Transaction"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
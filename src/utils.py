import os
import joblib
from datetime import datetime

def save_model(model, filename='model.pkl', folder='models'):
    """
    Saves a trained model to disk with joblib.
    """
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)
    joblib.dump(model, path)
    print(f"✅ Model saved to: {path}")

def load_model(filename='model.pkl', folder='models'):
    """Load a model from disk"""
    path = os.path.join(folder, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"No model found at {path}")
    print(f"✅ Model loaded from: {path}")
    return joblib.load(path)

def save_model_with_timestamp(model, prefix='churn_rf_model', folder='models'):
    """Save the model with a timestamp for version control."""
    timestamp = datetime.now().strftime("%y%m%d_%H%M")
    filename = f"{prefix}_{timestamp}.pkl"
    save_model(model, filename, folder)

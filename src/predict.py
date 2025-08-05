import pandas as pd
from src.utils import load_model
from src.preprocessing import preprocess_data

def predict_from_raw(df_raw: pd.DataFrame, model_path: str = 'models/churn_rf_final.pkl') -> pd.DataFrame:
    """
    Load model, preprocess raw data, and return predictions.

    Parameters:
    - df_raw (pd.DataFrame): Unprocessed  input data
    - model_path (str): Path to the saved model

    Returns: pd.DataFrame: Original data with churn predictions and probabilities 
    """

    # Load the trained model
    model = load_model(model_path)

    # Preprocesss raw data (ignore y)
    X_processed, _ = preprocess_data(df_raw.copy())

    # Predict churn
    y_pred = model.predict(X_processed)
    y_prob = model.predict_proba(X_processed)[:,1] if hasattr(model, "predict_proba") else None

    # Attach predictions
    df_result = df_raw.copy()
    df_result['Churn_Prediction'] = y_pred
    if y_pred is not None:
        df_result['Churn_Probability'] = y_prob

    return df_result
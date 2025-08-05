import pandas as pd
import os

def load_data(filepath: str = 'data/telco_churn.csv') ->pd.DataFrame:
    """
    load the Telco churn dataset from a CSV file.
    
    Parameters:
        filepath(str): Path to the CSV file.
    
    Retrurns:
        pd.DataFrame: Loaded dataset as a pandas DataFrame.
    
    Rises:
        FileNotFoundError: If the file does not exist.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found {filepath}")
    df = pd.read_csv(filepath)
    return df
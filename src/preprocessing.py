import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

def preprocess_data(df: pd.DataFrame, scaler=None, fit_scaler=True) -> tuple[pd.DataFrame, pd.Series]:
    """
    Steps:
    - Convert 'TotalCharges' to numeric
    - Impute missing 'TotalCharges'
    - Create engineered features
    - Encode categorical columns
    - Split features and target

    Parameters:
    - df (pd.DataFrame): Raw input DataFrame

    Returns: 
    - X (pd.DataFrame): Preprocessed features
    - y (pd.Series): Labels
    """

    # Change the TotalCharges values to numeric values
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    # Calculate Missing values in TotalCharges
    missing_total = df['TotalCharges'].isna()
    df.loc[missing_total, 'TotalCharges'] = df.loc[missing_total, 'MonthlyCharges'] * df.loc[missing_total, 'tenure']

    # Drop customerID if exists
    if 'customerID' in df.columns:
        df.drop(columns='customerID', inplace=True)

    # Replacing no service with no
    no_phone_flag_col = ['MultipleLines']
    no_internet_flag_col = [
        'OnlineSecurity',
        'OnlineBackup',
        'DeviceProtection',
        'TechSupport',
        'StreamingTV',
        'StreamingMovies'
        ]
    df[no_phone_flag_col] = df[no_phone_flag_col].replace('No phone service', 'No')
    df[no_internet_flag_col] = df[no_internet_flag_col].replace('No internet service', 'No')

    # Convert yes/no columns with 1/0
    yes_no_to_0_1_col = [
        'Partner',
        'PhoneService',
        'MultipleLines',
        'OnlineSecurity',
        'OnlineBackup',
        'DeviceProtection',
        'TechSupport',
        'StreamingTV',
        'StreamingMovies',
        'PaperlessBilling',
        'Churn',
        'Dependents'
    ]
    df[yes_no_to_0_1_col] = df[yes_no_to_0_1_col].replace({'Yes':1 , 'No':0}).astype(int)

    # One-hot encode categorial variables
    one_hot_cols = [
        'gender',
        'InternetService',
        'Contract',
        'PaymentMethod'
    ]
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False).set_output(transform='pandas')
    encoder.fit(df[one_hot_cols])
    one_hot_dummies = encoder.transform(df[one_hot_cols])
    df = pd.concat([df, one_hot_dummies], axis=1)
    df = df.drop(columns=one_hot_cols)

    # Binning
    df['tenure_bin'] = pd.cut(df['tenure'], bins = [-1, 15, 29, 43, 57, 72], labels=[1,2,3,4,5]).astype(int)
    df['MonthlyCharges_bin'] = pd.cut(df['MonthlyCharges'], bins=[10, 38.5, 58.45, 78.55, 98.65, 120], labels=[1,2,3,4,5]).astype(int)
    df['TotalCharges_bin'] = pd.cut(df['TotalCharges'], bins=[-1, 1736.96, 3473.92, 5210.88, 6947.84, np.inf], labels=[1,2,3,4,5]).astype(int) 

    # Polinomial Feature
    df['log_total_charges'] = np.sqrt(df['TotalCharges'])
    df['TotalCharges_squared'] = df['TotalCharges'] ** 2

    #Scaling numerical features
    numeric_cols = ['MonthlyCharges', 'TotalCharges', 'tenure', 'log_total_charges']
    if scaler is None:
        scaler = StandardScaler()
    if fit_scaler:
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    else:
        df[numeric_cols] = scaler.transform(df[numeric_cols])

    # Split X, y
    X = df.drop(columns='Churn')
    y = df['Churn']
    
    return X, y
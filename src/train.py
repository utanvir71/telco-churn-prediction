import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.model import perform_grid_search
from src.utils import save_model_with_timestamp
from src.evaluate import evaluate_model

# Load and preprocess
df = load_data('data/telco_churn.csv')
X, y = preprocess_data(df)

# Train/Test split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y,random_state=42)

#Define model config
models_and_params = {
    'RandomForest' : {
        'model': RandomForestClassifier(n_jobs=-1, random_state=42),
        'param_grid': {
            'select__k': [10, 12, 15, 18, 20, 22, 25],
            'model__n_estimators' :[100, 200, 300, 400, 500],
            'model__max_depth' : [None, 10, 20, 30, 40],
            'model__min_sample_split': [2,5,10,15,20],
            'model__min_sample_leaf': [1,2,4,6,8]
        }
    },
    'XGBoost': {
        'model': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
        'param_grid': {
            'select__k': [10, 12, 15, 18, 20, 22, 25],
            'model__n_estimators': [100, 200, 300, 400, 500],
            'model__max_depth': [3, 6, 9, 12, 15],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.2, 0.3],
            'model__subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
        }
    },
    'LightGBM': {
        'model': LGBMClassifier(random_state=42),
        'param_grid': {
            'select__k': [10, 12, 15, 18, 20, 22, 25],
            'model__n_estimators': [100, 200, 300, 400, 500],
            'model__max_depth': [-1, 10, 20, 30, 40],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.2, 0.3],
            'model__num_leaves': [15, 31, 63, 127, 255],
        }
    }
}

# Loop through models
best_model = None
best_score = 0
best_name = ""
for name, config in models_and_params.items():
    print(f"\n🔍 Tuning model: {name}")
    pipeline = Pipeline([
        ('select', SelectKBest(score_func=f_classif)),
        ('model', config['model'])
    ])
    tuned_model, result = perform_grid_search(
        pipeline, config['param_grid'],
        X_train, y_train, cv=5, scoring='accuracy'
    )
    print(f"Evaluating best {name} model...")
    metrics = evaluate_model(tuned_model, X_test, y_test)

    if metrics['accuracy'] > best_score:
        best_score = metrics['accuracy']
        best_model = tuned_model
        best_name = name


print(f"\n🏁 Best model: {best_name} with accuracy: {best_score:.4f}")
print("Fitting best model on entire dataset...")
best_model.fit(X, y)

# Save the final model
save_model_with_timestamp(best_model, prefix=f'churn_{best_name.lower()}')
print(f"✅ Final model Saved successfully.")
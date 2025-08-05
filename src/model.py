import numpy as np
from typing import Tuple
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold


def train_with_cross_validation(model, X, y, cv=5, scoring='accuracy') -> np.ndarray:
    """
    Trains the model using Stratified K-fold cross-validation.

    Parameters:
    - model: any sklearn-compatible estimator (e.g., RandomForestClassifier).
    - X: features (DataFrame or array).
    - y: labels (Series or array).
    - cv: number of cross-validation folds (default = 5).
    - scoring: metric to evaluate (default = 'accuracy').

    Returns:
    - scores: array of cross-validation scores.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skf, scoring=scoring)

    print("=== Cross-Validation Report ===")
    print(f"Fold Scores: {scores}")
    print(f"Mean {scoring}: {scores.mean():.4f}")
    print(f"Std Deviation: {scores.std():.4f}")
    print("================================")

    return scores


def perform_grid_search(model, param_grid, X, y, cv=5, scoring='accuracy') -> Tuple[object, dict]:
    """
    Performs GridSearchCV to tune hyperparameters.

    Parameters:
    - model: sklearn-compatible estimator.
    - param_grid: dictionary of hyperparameters to search.
    - X: training features.
    - y: training labels.
    - cv: number of folds (default = 5).
    - scoring: scoring metric (default = 'accuracy').

    Returns:
    - best_model: trained model with best hyperparameters.
    - cv_results: raw cross-validation results.
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    grid = GridSearchCV(
        model,
        param_grid=param_grid,
        cv=skf,
        scoring=scoring,
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X, y)

    print("=== Grid Search Results ===")
    print("Best Hyperparameters:", grid.best_params_)
    print(f"Best CV {scoring}: {grid.best_score_:.4f}")
    print("============================")

    return grid.best_estimator_, grid.cv_results_

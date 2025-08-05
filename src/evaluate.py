import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay
)

def evaluate_model(model, X_test, y_test, verbose=True)->dict:
    """
    - Evaluate a trained model and print classification metrics.
    - Return a dictionary of scores.
    """
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:,1]
        auc = roc_auc_score(y_test, y_proba)
    else:
        auc = None

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    if verbose:
        print("=== Evaluation Report ===")
        print("classsification Report:")
        print(classification_report(y_test, y_pred))
        print(f"Accuracy    :   {acc:.4f}")
        print(f"precision   :   {prec:.4f}")
        print(f"Recall      :   {rec:.4f}")
        print(f"f1 Score    :   {f1:.4f}")
        if auc is not None:
            print(f"AUC-ROC     :   {auc:.4f}")

    return {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1
    }


def plot_confusion_matrix(model, X_test, y_test):
    from sklearn.metrics import ConfusionMatrixDisplay
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=ax)
    ax.set_title("Confusion Matrix")
    return fig

def plot_roc_curve(model, X_test, y_test):
    from sklearn.metrics import roc_curve, auc
    import matplotlib.pyplot as plt

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)

        fig, ax = plt.subplots()
        ax.plot(fpr, tpr, color='blue', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
        ax.plot([0, 1], [0, 1], color='gray', linestyle='--')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve')
        ax.legend(loc='lower right')

        return fig
    else:
        return None

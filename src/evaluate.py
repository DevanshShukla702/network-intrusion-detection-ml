import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.model_selection import StratifiedKFold

def evaluate_model(model, X_test, y_test, title_prefix="Ensemble"):
    """
    Evaluates the trained model on test data, prints metrics, 
    and generates confusion matrix and ROC curves.
    """
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"--- {title_prefix} Metrics ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-Score : {f1:.4f}\n")

    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Benign", "Attack"],
                yticklabels=["Benign", "Attack"])
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title(f"{title_prefix} Confusion Matrix")
    plt.show()

    # ROC Curve
    if y_prob is not None:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(6, 4))
        plt.plot(fpr, tpr, lw=2, label=f"ROC curve (area = {roc_auc:.2f})")
        plt.plot([0, 1], [0, 1], color="gray", linestyle="--")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"{title_prefix} ROC Curve")
        plt.legend(loc="lower right")
        plt.show()

    return {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1}


def evaluate_cv(model, X, y, n_splits=10):
    """
    Performs exactly 10-fold cross validation.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    acc_list, prec_list, rec_list, f1_list = [], [], [], []
    
    print(f"Starting {n_splits}-Fold Cross Validation...")
    X_arr = X.values if hasattr(X, "values") else X
    
    for fold, (train_idx, test_idx) in enumerate(cv.split(X_arr, y), 1):
        print(f"  Fold {fold}/{n_splits}")
        Xtr, Xte = X_arr[train_idx], X_arr[test_idx]
        ytr, yte = y.iloc[train_idx] if hasattr(y, "iloc") else y[train_idx], y.iloc[test_idx] if hasattr(y, "iloc") else y[test_idx]
        
        model.fit(Xtr, ytr)
        y_pred = model.predict(Xte)
        
        acc_list.append(accuracy_score(yte, y_pred))
        prec_list.append(precision_score(yte, y_pred))
        rec_list.append(recall_score(yte, y_pred))
        f1_list.append(f1_score(yte, y_pred))
        
    cv_results = {
        "Accuracy_Mean": np.mean(acc_list), "Accuracy_STD": np.std(acc_list),
        "Precision_Mean": np.mean(prec_list), "Precision_STD": np.std(prec_list),
        "Recall_Mean": np.mean(rec_list), "Recall_STD": np.std(rec_list),
        "F1_Mean": np.mean(f1_list), "F1_STD": np.std(f1_list)
    }
    
    print("\nCross Validation Results:")
    for k, v in cv_results.items():
        print(f"  {k}: {v:.4f}")
        
    return cv_results

if __name__ == "__main__":
    pass

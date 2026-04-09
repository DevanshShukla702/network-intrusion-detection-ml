import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.impute import SimpleImputer
import os

def select_top_features(X, y, top_k=30, output_dir="results"):
    """
    Uses XGBClassifier feature importance to select the top_k features.
    """
    print("Imputing missing values for feature selection...")
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)

    feature_names = np.array(X.columns)

    print(f"Fitting XGBClassifier to determine top {top_k} features...")
    xgb_fs = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    xgb_fs.fit(X_imputed, y)

    importances = xgb_fs.feature_importances_
    ranking = np.argsort(importances)[::-1]

    top_indices = ranking[:top_k]
    selected_features = feature_names[top_indices].tolist()

    if "Timestamp" in selected_features:
        selected_features.remove("Timestamp")
        
    print(f"Selected Top {len(selected_features)} features: {selected_features}")
    
    os.makedirs(output_dir, exist_ok=True)
    features_df = pd.DataFrame({"Selected_Features": selected_features})
    features_df.to_csv(os.path.join(output_dir, f"top_{top_k}_features.csv"), index=False)

    return selected_features

if __name__ == "__main__":
    pass

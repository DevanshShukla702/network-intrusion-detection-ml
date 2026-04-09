import joblib
import os
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

def build_ensemble_pipeline():
    """
    Builds the final soft voting ensemble pipeline including median imputation and robust scaling.
    Based on the architecture from CICIDS_Cleaned.ipynb
    """
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    xgb = XGBClassifier(
        eval_metric='logloss',
        random_state=42,
        use_label_encoder=False,
        n_jobs=-1
    )

    svm = LinearSVC(random_state=42)
    # Calibrate SVM to enable predict_proba
    svm_calibrated = CalibratedClassifierCV(svm)

    ensemble_soft = VotingClassifier(
        estimators=[
            ('rf', rf),
            ('xgb', xgb),
            ('svm', svm_calibrated)
        ],
        voting='soft'
    )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        ("classifier", ensemble_soft)
    ])

    return pipeline

def train_and_save_model(pipeline, X_train, y_train, output_dir="results"):
    """
    Trains the pipeline on the provided training set and saves the model structure.
    """
    print("Training the ensemble pipeline... This may take a while.")
    pipeline.fit(X_train, y_train)
    
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "final_pipeline_model.pkl")
    joblib.dump(pipeline, model_path)
    print(f"Model successfully saved to {model_path}")
    
    return pipeline

if __name__ == "__main__":
    pass

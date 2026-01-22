# model/model_development.py
# ============================================================
# Wine Cultivar Origin Prediction System - Model Development
# FIX: bulletproof save path + debug prints + folder creation
# Saves to: <project_root>/model/wine_cultivar_model.pkl
# ============================================================

import os
import sys
import traceback
import joblib
import pandas as pd

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, classification_report
)

# Exactly 6 allowed input features
SELECTED_FEATURES = [
    "alcohol",
    "malic_acid",
    "alcalinity_of_ash",
    "magnesium",
    "flavanoids",
    "proline",
]


def project_root_from_this_file() -> str:
    """
    This file is: <project_root>/model/model_development.py
    So project root is one level up from this file's directory.
    """
    model_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(model_dir)


def get_model_path() -> str:
    root = project_root_from_this_file()
    model_dir = os.path.join(root, "model")
    os.makedirs(model_dir, exist_ok=True)  # ensure folder exists
    return os.path.join(model_dir, "wine_cultivar_model.pkl")


def load_and_prepare_data():
    data = load_wine()
    X_full = pd.DataFrame(data.data, columns=data.feature_names)

    # Feature selection
    X = X_full[SELECTED_FEATURES].copy()

    # Target: 0,1,2 (3 cultivars)
    y = pd.Series(data.target)

    return X, y


def build_pipeline() -> Pipeline:
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),  # scaling mandatory
        ("model", LogisticRegression(
            max_iter=3000,
            solver="lbfgs",
            random_state=42
        )),
    ])


def main():
    model_path = get_model_path()

    print("=== Wine Cultivar Model Development (FIXED SAVE) ===")
    print("Current working directory:", os.getcwd())
    print("Script file path          :", os.path.abspath(__file__))
    print("Project root (detected)   :", project_root_from_this_file())
    print("Model will be saved to    :", model_path)

    try:
        X, y = load_and_prepare_data()

        # Missing values check (even if none)
        missing = int(X.isna().sum().sum())
        print("Missing values in X (before impute):", missing)
        print("Selected features:", SELECTED_FEATURES)
        print("Classes present:", sorted(y.unique().tolist()))

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        pipeline = build_pipeline()
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)

        # Metrics (multiclass)
        acc = accuracy_score(y_test, y_pred)
        prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

        print("\n=== Metrics ===")
        print(f"Accuracy        : {acc:.4f}")
        print(f"Precision (macro): {prec_macro:.4f}")
        print(f"Recall (macro)   : {rec_macro:.4f}")
        print(f"F1-score (macro) : {f1_macro:.4f}")

        print("\n=== Classification Report ===")
        print(classification_report(y_test, y_pred, zero_division=0))

        payload = {
            "pipeline": pipeline,
            "selected_features": SELECTED_FEATURES,
            "class_names": {0: "Cultivar 1", 1: "Cultivar 2", 2: "Cultivar 3"},
            "note": "Educational use only."
        }

        # SAVE
        joblib.dump(payload, model_path)

        # VERIFY file created
        if not os.path.exists(model_path):
            raise RuntimeError("Model save attempted but file not found after joblib.dump().")

        size = os.path.getsize(model_path)
        print("\n✅ Model saved successfully.")
        print("Saved file exists:", True, "| Size (bytes):", size)

        # RELOAD DEMO (no retraining)
        loaded = joblib.load(model_path)
        sample = X_test.iloc[[0]]
        pred = int(loaded["pipeline"].predict(sample)[0])
        print("\n=== Reload Test (No Retraining) ===")
        print("Prediction:", loaded["class_names"][pred])
        print("Sample input:", sample.to_dict(orient="records")[0])

    except Exception as e:
        print("\n❌ ERROR: Model was NOT saved.")
        print("Reason:", repr(e))
        print("\n--- Full traceback ---")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

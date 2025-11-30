import argparse
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from xgboost import XGBClassifier

from feature_engineering import basic_clean, select_features, prepare_target, NUMERIC_WEATHER_COLS, BINARY_INFRA_COLS, CATEGORICAL_COLS
from utils import save_artifact, save_json

RANDOM_STATE = 42

def build_preprocessor(numeric_cols, binary_cols, categorical_cols):
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    binary_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("bin", binary_transformer, binary_cols + ["is_interstate","is_highway","is_rural","is_city_street","is_weekend","rush_hour"]),
            ("cat", categorical_transformer, categorical_cols + ["hour","dayofweek","month"])
        ],
        remainder="drop"
    )
    return preprocessor

def get_models():
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=100, max_depth=None, min_samples_split=2, min_samples_leaf=1,
            n_jobs=-1, random_state=RANDOM_STATE, class_weight="balanced_subsample"
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1.0, objective="multi:softprob", eval_metric="mlogloss", random_state=RANDOM_STATE, use_label_encoder=False
        ),
        "GradBoost": GradientBoostingClassifier(random_state=RANDOM_STATE)
    }
    return models

def main(data_path: str, target: str):
    print(f"Loading data: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Rows: {len(df):,}  Columns: {len(df.columns)}")

    # Basic cleaning / feature engineering
    df = basic_clean(df)

    # Select features and target
    X_all, keep_cols = select_features(df)
    y = prepare_target(df, target)

    # Drop rows with missing target
    mask = y.notna()
    X_all, y = X_all.loc[mask], y.loc[mask]

    # Define column groups for preprocessor
    numeric_cols = [c for c in NUMERIC_WEATHER_COLS if c in X_all.columns]
    binary_cols = [c for c in BINARY_INFRA_COLS if c in X_all.columns]
    categorical_cols = [c for c in ["Weather_Condition","Sunrise_Sunset","State"] if c in X_all.columns]

    preprocessor = build_preprocessor(numeric_cols, binary_cols, categorical_cols)

    # Split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y if len(np.unique(y))>1 else None
    )

    results = {}
    best_auc = -np.inf
    best_name = None
    best_pipeline = None

    for name, model in get_models().items():
        pipe = Pipeline(steps=[("pre", preprocessor), ("clf", model)])
        pipe.fit(X_train, y_train)
        y_prob = None
        try:
            y_prob = pipe.predict_proba(X_test)
            if y_prob.ndim == 1:
                auc = roc_auc_score(y_test, y_prob)
            else:
                from sklearn.preprocessing import label_binarize
                classes = np.unique(y)
                Y_test_bin = label_binarize(y_test, classes=classes)
                auc = roc_auc_score(Y_test_bin, y_prob, average="macro", multi_class="ovr")
        except Exception:
            auc = np.nan

        y_pred = pipe.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True)
        cm = confusion_matrix(y_test, y_pred)

        results[name] = {"auc": float(auc) if not np.isnan(auc) else None, "report": report, "confusion_matrix": cm.tolist()}
        print(f"\n=== {name} ===")
        if auc is not None and not np.isnan(auc):
            print(f"AUC: {auc:.4f}")
        print(classification_report(y_test, y_pred))

        if np.isnan(auc):
            auc_proxy = report.get("weighted avg", {}).get("f1-score", 0.0)
            score_for_compare = auc_proxy
        else:
            score_for_compare = auc

        if score_for_compare > best_auc:
            best_auc = score_for_compare
            best_name = name
            best_pipeline = pipe

    # Persist artifacts
    model_path = save_artifact(best_pipeline, "best_model.pkl")
    print(f"\nSaved best model ({best_name}) to: {model_path}")

    feature_columns = list(X_all.columns)
    save_json({"feature_columns": feature_columns, "best_model": best_name, "metric":"AUC_or_F1", "score": float(best_auc)}, "feature_columns.json")

    save_json(results, "eval_results.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/sample_accidents_dataset.csv", help="Path to accidents CSV")
    parser.add_argument("--target", type=str, default="Severity")
    args = parser.parse_args()
    main(args.data_path, args.target)

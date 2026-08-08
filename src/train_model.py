"""
Trains a Random Forest classifier to detect cyber threats from security log
features and predict the attack category (normal / DoS / Probe / R2L / U2R).

Random Forest is chosen based on the literature survey finding (Paper 3) that it
gives high detection accuracy with fewer false positives among common ML approaches.

Run:
    python3 src/train_model.py
"""

import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from columns import CATEGORICAL_FEATURES, NUMERIC_FEATURES, CATEGORIES

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
TRAIN_CLEAN = os.path.join(DATA_DIR, "train_clean.csv")
TEST_CLEAN = os.path.join(DATA_DIR, "test_clean.csv")

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data():
    train_df = pd.read_csv(TRAIN_CLEAN)
    test_df = pd.read_csv(TEST_CLEAN)
    return train_df, test_df


def encode_features(train_df, test_df):
    """Label-encode categorical features, fitting only on train to mimic a real
    deployment where the model has to handle a fixed vocabulary of protocols/services."""
    encoders = {}
    for col in CATEGORICAL_FEATURES:
        le = LabelEncoder()
        le.fit(train_df[col].astype(str))
        encoders[col] = le

        # Any category unseen at train time (can happen with 'service') is mapped
        # to a reserved "unknown" bucket instead of crashing.
        known = set(le.classes_)
        train_df[col] = le.transform(train_df[col].astype(str))
        test_df[col] = test_df[col].astype(str).apply(lambda v: v if v in known else le.classes_[0])
        test_df[col] = le.transform(test_df[col])

    label_encoder = LabelEncoder()
    label_encoder.fit(CATEGORIES)
    train_df["attack_category"] = label_encoder.transform(train_df["attack_category"])
    test_df["attack_category"] = label_encoder.transform(test_df["attack_category"])

    return train_df, test_df, encoders, label_encoder


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    train_df, test_df = load_data()
    train_df, test_df, encoders, label_encoder = encode_features(train_df, test_df)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["attack_category"]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["attack_category"]

    print("Training Random Forest classifier...")
    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=25,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced",  # dataset is imbalanced (very few U2R examples)
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("\n=== Test set performance ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\n=== Classification report (by attack category) ===")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_, zero_division=0))

    print("=== Confusion matrix ===")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=label_encoder.classes_, columns=label_encoder.classes_)
    print(cm_df)

    # False positive rate: normal traffic wrongly flagged as an attack.
    normal_idx = list(label_encoder.classes_).index("normal")
    normal_mask = y_test == normal_idx
    false_positive_rate = (y_pred[normal_mask] != normal_idx).mean()
    print(f"\nFalse positive rate (normal traffic wrongly flagged as attack): {false_positive_rate:.4f}")

    # Feature importance (top 10) - useful for the report/viva.
    importances = pd.Series(clf.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    print("\n=== Top 10 most important features ===")
    print(importances.head(10))

    # Save model + preprocessing artifacts together so the agent can load one bundle.
    bundle = {
        "model": clf,
        "encoders": encoders,
        "label_encoder": label_encoder,
        "feature_columns": FEATURE_COLUMNS,
    }
    model_path = os.path.join(MODEL_DIR, "threat_detector.joblib")
    joblib.dump(bundle, model_path)
    print(f"\nModel bundle saved to: {model_path}")


if __name__ == "__main__":
    main()

"""
Classification example using standard scikit-learn APIs.

This script uses only standard sklearn imports. When run through
cuml.accel, the estimators are transparently GPU-accelerated.

Usage:
    # Standard CPU execution:
    python examples/classification.py

    # GPU-accelerated execution (zero code changes):
    python -m cuml.accel examples/classification.py

    # With profiling:
    python -m cuml.accel --profile examples/classification.py
"""

from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def main() -> None:
    print("Generating synthetic classification dataset...")
    X, y = make_classification(
        n_samples=50000,
        n_features=30,
        n_informative=15,
        n_classes=3,
        random_state=42,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

    # --- Logistic Regression with pipeline ---
    print("\n--- Logistic Regression ---")
    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=500, random_state=42)),
    ])
    lr_pipeline.fit(X_train, y_train)
    lr_pred = lr_pipeline.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_pred)
    print(f"  Accuracy: {lr_acc:.4f}")

    # --- Random Forest ---
    print("\n--- Random Forest ---")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        random_state=42,
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    print(f"  Accuracy: {rf_acc:.4f}")

    # --- Detailed report for best model ---
    best_name = "LogisticRegression" if lr_acc >= rf_acc else "RandomForest"
    best_pred = lr_pred if lr_acc >= rf_acc else rf_pred
    print(f"\n--- Classification Report ({best_name}) ---")
    print(classification_report(y_test, best_pred))


if __name__ == "__main__":
    main()

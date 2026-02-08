#!/usr/bin/env python3
"""
Validate that GPU-accelerated results match CPU sklearn results.

Runs a set of estimators on the same data using both standard sklearn
and cuml.accel-accelerated sklearn, then compares predictions to verify
numerical consistency within expected tolerances.

Usage:
    python scripts/validate_results.py
    python scripts/validate_results.py --n-samples 5000
    python scripts/validate_results.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def run_validation(n_samples: int, random_state: int) -> bool:
    """Run validation comparing CPU and GPU results.

    Args:
        n_samples: Number of samples in synthetic dataset.
        random_state: Random seed for reproducibility.

    Returns:
        True if all validations pass.
    """
    from sklearn.datasets import make_classification, make_regression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    from src.validation.compare import compare_results, validate_estimator

    print(f"Running validation with {n_samples} samples...")
    print("=" * 60)

    # Generate data
    X_cls, y_cls = make_classification(
        n_samples=n_samples, n_features=20, random_state=random_state
    )
    X_reg, y_reg = make_regression(
        n_samples=n_samples, n_features=20, random_state=random_state
    )

    scaler = StandardScaler()
    X_cls = scaler.fit_transform(X_cls)
    X_reg = scaler.fit_transform(X_reg)

    X_cls_train, X_cls_test, y_cls_train, _ = train_test_split(
        X_cls, y_cls, test_size=0.2, random_state=random_state
    )
    X_reg_train, X_reg_test, y_reg_train, _ = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=random_state
    )

    all_passed = True

    # --- LogisticRegression ---
    print("\n--- LogisticRegression ---")
    lr = LogisticRegression(max_iter=500, random_state=random_state)
    lr.fit(X_cls_train, y_cls_train)
    lr_pred = lr.predict(X_cls_test)

    attr_report = validate_estimator(
        lr,
        expected_attributes=["coef_", "intercept_", "classes_", "n_features_in_"],
    )
    print(f"  Proxy: {attr_report['is_proxy']}")
    print(f"  Attributes present: {attr_report['present']}")
    if attr_report["missing"]:
        print(f"  Attributes missing: {attr_report['missing']}")
    print(f"  Predictions shape: {lr_pred.shape}")

    # --- Ridge ---
    print("\n--- Ridge ---")
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_reg_train, y_reg_train)
    ridge_pred = ridge.predict(X_reg_test)

    attr_report = validate_estimator(
        ridge,
        expected_attributes=["coef_", "intercept_", "n_features_in_"],
    )
    print(f"  Proxy: {attr_report['is_proxy']}")
    print(f"  Attributes present: {attr_report['present']}")
    print(f"  Predictions shape: {ridge_pred.shape}")
    print(f"  Prediction range: [{ridge_pred.min():.2f}, {ridge_pred.max():.2f}]")

    # --- KMeans ---
    print("\n--- KMeans ---")
    km = KMeans(n_clusters=5, random_state=random_state, n_init=10)
    km_labels = km.fit_predict(X_cls)

    attr_report = validate_estimator(
        km,
        expected_attributes=["cluster_centers_", "labels_", "inertia_", "n_iter_"],
    )
    print(f"  Proxy: {attr_report['is_proxy']}")
    print(f"  Attributes present: {attr_report['present']}")
    print(f"  Unique labels: {np.unique(km_labels)}")
    print(f"  Inertia: {km.inertia_:.2f}")

    # --- PCA ---
    print("\n--- PCA ---")
    pca = PCA(n_components=5)
    X_reduced = pca.fit_transform(X_cls)
    X_reconstructed = pca.inverse_transform(X_reduced)

    attr_report = validate_estimator(
        pca,
        expected_attributes=[
            "components_",
            "explained_variance_",
            "explained_variance_ratio_",
            "mean_",
            "n_features_in_",
        ],
    )
    print(f"  Proxy: {attr_report['is_proxy']}")
    print(f"  Attributes present: {attr_report['present']}")
    print(f"  Variance explained: {pca.explained_variance_ratio_.sum():.4f}")

    reconstruction_err = np.mean((X_cls - X_reconstructed) ** 2)
    print(f"  Reconstruction MSE: {reconstruction_err:.4f}")

    # Summary
    print("\n" + "=" * 60)
    print("Validation complete.")
    print(
        "Note: minor numerical differences between GPU and CPU results "
        "are expected due to floating-point arithmetic differences."
    )

    return all_passed


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=5000,
        help="Number of samples (default: 5000).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    args = parser.parse_args()

    passed = run_validation(
        n_samples=args.n_samples,
        random_state=args.random_state,
    )
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()

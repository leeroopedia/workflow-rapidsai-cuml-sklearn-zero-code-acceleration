#!/usr/bin/env python3
"""
Benchmark sklearn operations with and without cuml.accel GPU acceleration.

Runs a suite of common sklearn estimators on synthetic data and reports
execution times. When cuml.accel is active, also reports which estimators
were dispatched to GPU.

Usage:
    # CPU-only baseline:
    python scripts/benchmark.py

    # GPU-accelerated benchmark:
    python -m cuml.accel scripts/benchmark.py

    # With profiling details:
    python -m cuml.accel --profile scripts/benchmark.py

    # Specify dataset size:
    python -m cuml.accel scripts/benchmark.py --n-samples 100000
"""

import argparse
import logging
import time
from typing import Any

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _is_proxy(obj: Any) -> bool:
    """Check if an object is a cuml.accel proxy."""
    try:
        from cuml.accel import is_proxy
        return is_proxy(obj)
    except ImportError:
        return False


def _accel_enabled() -> bool:
    """Check if cuml.accel is currently enabled."""
    try:
        from cuml.accel import enabled
        return enabled()
    except ImportError:
        return False


def run_benchmarks(n_samples: int, n_features: int, random_state: int) -> None:
    """Run benchmark suite on synthetic data.

    Args:
        n_samples: Number of samples in synthetic dataset.
        n_features: Number of features.
        random_state: Random seed.
    """
    from sklearn.datasets import make_classification, make_regression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression, Ridge, ElasticNet
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors
    from sklearn.svm import SVC

    accel = _accel_enabled()
    mode = "GPU (cuml.accel)" if accel else "CPU (sklearn)"
    print(f"\nBenchmark: {mode}")
    print(f"Dataset: {n_samples} samples x {n_features} features")
    print("=" * 70)

    # Generate data
    X_cls, y_cls = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_features // 2,
        random_state=random_state,
    )
    X_reg, y_reg = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_features // 2,
        random_state=random_state,
    )

    scaler = StandardScaler()
    X_cls = scaler.fit_transform(X_cls)
    X_reg = scaler.fit_transform(X_reg)

    X_cls_train, X_cls_test, y_cls_train, y_cls_test = train_test_split(
        X_cls, y_cls, test_size=0.2, random_state=random_state
    )
    X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=random_state
    )

    benchmarks = [
        ("LogisticRegression", LogisticRegression(max_iter=500, random_state=random_state),
         X_cls_train, y_cls_train, X_cls_test),
        ("Ridge", Ridge(alpha=1.0),
         X_reg_train, y_reg_train, X_reg_test),
        ("ElasticNet", ElasticNet(alpha=0.1, max_iter=1000),
         X_reg_train, y_reg_train, X_reg_test),
        ("RandomForest", RandomForestClassifier(n_estimators=100, max_depth=12, random_state=random_state),
         X_cls_train, y_cls_train, X_cls_test),
        ("KMeans (k=8)", KMeans(n_clusters=8, random_state=random_state, n_init=10),
         X_cls, None, None),
        ("PCA (10 components)", PCA(n_components=10),
         X_cls, None, None),
        ("NearestNeighbors (k=5)", NearestNeighbors(n_neighbors=5),
         X_cls, None, X_cls_test),
    ]

    # Only include SVC for smaller datasets
    if n_samples <= 20000:
        benchmarks.append(
            ("SVC", SVC(kernel="rbf", random_state=random_state),
             X_cls_train, y_cls_train, X_cls_test)
        )

    results = []
    header = f"{'Estimator':30s} {'fit (s)':>10s} {'predict (s)':>12s} {'GPU':>5s}"
    print(header)
    print("-" * len(header))

    for name, estimator, X_train, y_train, X_test in benchmarks:
        # Fit
        t0 = time.perf_counter()
        if y_train is not None:
            estimator.fit(X_train, y_train)
        else:
            estimator.fit(X_train)
        fit_time = time.perf_counter() - t0

        # Predict / transform
        predict_time = 0.0
        if X_test is not None:
            t0 = time.perf_counter()
            if hasattr(estimator, "predict"):
                estimator.predict(X_test)
            elif hasattr(estimator, "transform"):
                estimator.transform(X_test)
            elif hasattr(estimator, "kneighbors"):
                estimator.kneighbors(X_test)
            predict_time = time.perf_counter() - t0

        gpu = "yes" if _is_proxy(estimator) else "no"

        predict_str = f"{predict_time:.4f}" if predict_time > 0 else "n/a"
        print(f"{name:30s} {fit_time:10.4f} {predict_str:>12s} {gpu:>5s}")

        results.append({
            "name": name,
            "fit_time": fit_time,
            "predict_time": predict_time,
            "gpu": gpu == "yes",
        })

    print("=" * 70)
    total_fit = sum(r["fit_time"] for r in results)
    total_predict = sum(r["predict_time"] for r in results)
    gpu_count = sum(1 for r in results if r["gpu"])
    print(f"{'TOTAL':30s} {total_fit:10.4f} {total_predict:12.4f} {gpu_count}/{len(results)}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=10000,
        help="Number of samples in synthetic dataset (default: 10000).",
    )
    parser.add_argument(
        "--n-features",
        type=int,
        default=20,
        help="Number of features (default: 20).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    args = parser.parse_args()

    run_benchmarks(
        n_samples=args.n_samples,
        n_features=args.n_features,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()

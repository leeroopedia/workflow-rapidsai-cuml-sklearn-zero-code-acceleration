"""
Programmatic activation example.

Demonstrates how to activate cuml.accel from within Python code,
rather than using the CLI. This approach is useful when you need
fine-grained control or conditional activation.

IMPORTANT: cuml.accel.install() must be called BEFORE importing
any sklearn, umap, or hdbscan modules.

Usage:
    python examples/programmatic_activation.py
"""

import sys


def main() -> None:
    # Step 1: Activate the accelerator (before sklearn imports)
    print("Step 1: Activating cuml.accel...")
    try:
        import cuml.accel

        cuml.accel.install(log_level="info")
        print("  Accelerator activated.")
        gpu_available = True
    except ImportError:
        print("  cuml.accel not available. Running on CPU.")
        gpu_available = False

    # Step 2: Now import sklearn as usual
    print("\nStep 2: Importing scikit-learn...")
    from sklearn.linear_model import Ridge
    from sklearn.datasets import make_regression
    from sklearn.model_selection import train_test_split

    # Step 3: Run standard sklearn code
    print("\nStep 3: Running sklearn code...")
    X, y = make_regression(
        n_samples=10000, n_features=20, random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    print(f"  Ridge R^2 score: {score:.4f}")

    # Step 4: Check if model is GPU-accelerated
    if gpu_available:
        is_gpu = cuml.accel.is_proxy(model)
        print(f"\n  Running on GPU: {is_gpu}")
    else:
        print(f"\n  Running on CPU (no GPU available)")

    print("\nDone.")


if __name__ == "__main__":
    main()

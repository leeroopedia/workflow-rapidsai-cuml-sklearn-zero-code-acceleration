"""
Regression example using standard scikit-learn APIs.

Demonstrates LinearRegression, Ridge, and ElasticNet with
GPU acceleration through cuml.accel.

Usage:
    # Standard CPU execution:
    python examples/regression.py

    # GPU-accelerated execution:
    python -m cuml.accel examples/regression.py
"""

from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


def main() -> None:
    print("Generating synthetic regression dataset...")
    X, y = make_regression(
        n_samples=50000,
        n_features=30,
        n_informative=15,
        noise=10.0,
        random_state=42,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge (alpha=1.0)": Ridge(alpha=1.0),
        "ElasticNet (alpha=0.1)": ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=1000),
    }

    for name, model in models.items():
        print(f"\n--- {name} ---")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        print(f"  MSE: {mse:.4f}")
        print(f"  R^2: {r2:.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()

"""
Dimensionality reduction example using standard scikit-learn APIs.

Demonstrates PCA and UMAP with GPU acceleration. UMAP requires
the umap-learn package to be installed.

Usage:
    # Standard CPU execution:
    python examples/dimensionality_reduction.py

    # GPU-accelerated execution:
    python -m cuml.accel examples/dimensionality_reduction.py
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def main() -> None:
    print("Generating synthetic dataset...")
    X, y = make_classification(
        n_samples=20000,
        n_features=50,
        n_informative=20,
        n_classes=5,
        random_state=42,
    )
    X = StandardScaler().fit_transform(X)
    print(f"  Original shape: {X.shape}")

    # --- PCA ---
    print("\n--- PCA (n_components=10) ---")
    pca = PCA(n_components=10)
    X_pca = pca.fit_transform(X)
    print(f"  Reduced shape:              {X_pca.shape}")
    print(f"  Explained variance (total): {pca.explained_variance_ratio_.sum():.4f}")
    print(f"  Top 3 component variances:  {pca.explained_variance_ratio_[:3]}")

    # Test inverse transform round-trip
    X_reconstructed = pca.inverse_transform(X_pca)
    reconstruction_error = np.mean((X - X_reconstructed) ** 2)
    print(f"  Reconstruction MSE:         {reconstruction_error:.4f}")

    # --- UMAP (optional) ---
    try:
        from umap import UMAP

        print("\n--- UMAP (n_components=2) ---")
        umap = UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
        X_umap = umap.fit_transform(X)
        print(f"  Reduced shape: {X_umap.shape}")
        print(f"  Embedding range X: [{X_umap[:, 0].min():.2f}, {X_umap[:, 0].max():.2f}]")
        print(f"  Embedding range Y: [{X_umap[:, 1].min():.2f}, {X_umap[:, 1].max():.2f}]")
    except ImportError:
        print("\n[Skipping UMAP: umap-learn not installed]")

    print("\nDone.")


if __name__ == "__main__":
    main()

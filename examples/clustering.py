"""
Clustering example using standard scikit-learn APIs.

Demonstrates KMeans, DBSCAN, and preprocessing with StandardScaler.
When run through cuml.accel, these operations are GPU-accelerated.

Usage:
    # Standard CPU execution:
    python examples/clustering.py

    # GPU-accelerated execution:
    python -m cuml.accel examples/clustering.py
"""

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


def main() -> None:
    print("Generating synthetic clustering dataset...")
    X, y_true = make_blobs(
        n_samples=20000,
        n_features=10,
        centers=5,
        cluster_std=1.0,
        random_state=42,
    )
    X = StandardScaler().fit_transform(X)
    print(f"  Data shape: {X.shape}")

    # --- KMeans ---
    print("\n--- KMeans (k=5) ---")
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    kmeans_labels = kmeans.fit_predict(X)
    kmeans_sil = silhouette_score(X, kmeans_labels)
    print(f"  Inertia:          {kmeans.inertia_:.2f}")
    print(f"  Silhouette Score: {kmeans_sil:.4f}")

    # --- DBSCAN ---
    print("\n--- DBSCAN (eps=0.5) ---")
    dbscan = DBSCAN(eps=0.5, min_samples=5)
    dbscan_labels = dbscan.fit_predict(X)
    n_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
    n_noise = (dbscan_labels == -1).sum()
    print(f"  Clusters found:   {n_clusters}")
    print(f"  Noise points:     {n_noise}")
    if n_clusters > 1:
        mask = dbscan_labels != -1
        dbscan_sil = silhouette_score(X[mask], dbscan_labels[mask])
        print(f"  Silhouette Score: {dbscan_sil:.4f}")

    print("\nDone.")


if __name__ == "__main__":
    main()

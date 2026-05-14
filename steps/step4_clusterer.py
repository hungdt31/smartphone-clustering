# steps/step4_clusterer.py
# ============================================================
# BƯỚC 4: CHẠY CÁC THUẬT TOÁN CLUSTERING
# ============================================================

import numpy as np
from sklearn.cluster import MiniBatchKMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from utils.logger import PipelineLogger


class BaseClusterer:
    """Abstract base — mọi clusterer đều kế thừa."""

    name: str = "Base"

    def __init__(self, silhouette_sample_size: int = 10_000):
        self._logger = PipelineLogger()
        self.labels_ = None
        self.model_  = None
        self.silhouette_sample_size = silhouette_sample_size

    def fit(self, X) -> np.ndarray:
        raise NotImplementedError

    def _print_metrics(self, X, labels: np.ndarray):
        """In Silhouette và Davies-Bouldin (bỏ qua noise -1)."""
        valid_mask = labels != -1
        n_clusters = len(set(labels[valid_mask]))
        n_noise    = (labels == -1).sum()

        self._logger.kv("Số cluster",    n_clusters)
        self._logger.kv("Noise points",  f"{n_noise} ({n_noise/len(labels)*100:.1f}%)")

        if n_clusters >= 2:
            X_v   = X[valid_mask] if hasattr(X, "__getitem__") else X.values[valid_mask]
            l_v   = labels[valid_mask]
            sample_size = min(self.silhouette_sample_size, len(l_v))
            sil   = silhouette_score(X_v, l_v, sample_size=sample_size, random_state=42)
            dbi   = davies_bouldin_score(X_v, labels[valid_mask])
            self._logger.kv("Silhouette ↑",     round(sil, 4))
            self._logger.kv("Davies-Bouldin ↓", round(dbi, 4))
            return sil, dbi
        return None, None


# ----------------------------------------------------------

class KMeansClusterer(BaseClusterer):
    name = "kmeans"

    def __init__(self, k: int, random_state: int = 42, silhouette_sample_size: int = 10_000):
        super().__init__(silhouette_sample_size=silhouette_sample_size)
        self.k = k
        self.model_ = MiniBatchKMeans(
            n_clusters=k,
            random_state=random_state,
            n_init=10,
            batch_size=8192,
        )

    def fit(self, X) -> np.ndarray:
        print(f"\n  --- K-Means (k={self.k}) ---")
        self.labels_ = self.model_.fit_predict(X)
        self._print_metrics(X, self.labels_)
        return self.labels_

    @property
    def cluster_centers(self):
        return self.model_.cluster_centers_


# ----------------------------------------------------------

class HierarchicalClusterer(BaseClusterer):
    name = "hierarchical"

    def __init__(self, k: int, linkage: str = "ward", silhouette_sample_size: int = 10_000):
        super().__init__(silhouette_sample_size=silhouette_sample_size)
        self.k       = k
        self.linkage = linkage
        self.model_  = AgglomerativeClustering(n_clusters=k, linkage=linkage)

    def fit(self, X) -> np.ndarray:
        print(f"\n  --- Hierarchical ({self.linkage}, k={self.k}) ---")
        self.labels_ = self.model_.fit_predict(X)
        self._print_metrics(X, self.labels_)
        return self.labels_


# ----------------------------------------------------------

class DBSCANClusterer(BaseClusterer):
    name = "dbscan"

    def __init__(self, eps: float = 1.5, min_samples: int = 5, silhouette_sample_size: int = 10_000):
        super().__init__(silhouette_sample_size=silhouette_sample_size)
        self.model_ = DBSCAN(eps=eps, min_samples=min_samples)

    def fit(self, X) -> np.ndarray:
        print(f"\n  --- DBSCAN (eps={self.model_.eps}, min_samples={self.model_.min_samples}) ---")
        self.labels_ = self.model_.fit_predict(X)
        self._print_metrics(X, self.labels_)
        return self.labels_


# ----------------------------------------------------------

class Clusterer:
    """
    Facade — quản lý và chạy tất cả các clusterer.

    Attributes
    ----------
    labels_ : dict  {'kmeans': ndarray, 'hierarchical': ndarray, 'dbscan': ndarray}
    models_ : dict  map tên → instance BaseClusterer
    """

    def __init__(self, k: int,
                 dbscan_eps: float = 1.5,
                 dbscan_min_samples: int = 5,
                 silhouette_sample_size: int = 10_000,
                 heavy_method_max_rows: int | None = 50_000):
        self._logger = PipelineLogger()
        self.heavy_method_max_rows = heavy_method_max_rows
        self._clusterers = [
            KMeansClusterer(k=k, silhouette_sample_size=silhouette_sample_size),
            HierarchicalClusterer(k=k, silhouette_sample_size=silhouette_sample_size),
            DBSCANClusterer(
                eps=dbscan_eps,
                min_samples=dbscan_min_samples,
                silhouette_sample_size=silhouette_sample_size,
            ),
        ]
        self.labels_ = {}
        self.models_ = {}

    # ----------------------------------------------------------
    def fit_all(self, X) -> dict:
        """Chạy tất cả thuật toán, lưu labels vào self.labels_."""
        self._logger.section("BƯỚC 4: CHẠY CÁC THUẬT TOÁN")
        for cl in self._clusterers:
            if (
                cl.name in {"hierarchical", "dbscan"}
                and self.heavy_method_max_rows is not None
                and len(X) > self.heavy_method_max_rows
            ):
                self._logger.warn(
                    f"Bỏ qua {cl.name} trên {len(X):,} dòng vì rất nặng. "
                    f"Giới hạn hiện tại: {self.heavy_method_max_rows:,}. "
                    "Dùng --heavy-method-max-rows 0 nếu vẫn muốn chạy toàn bộ."
                )
                continue
            labels = cl.fit(X)
            self.labels_[cl.name] = labels
            self.models_[cl.name] = cl
        return self.labels_

    def get_labels(self, method: str) -> np.ndarray:
        return self.labels_[method]

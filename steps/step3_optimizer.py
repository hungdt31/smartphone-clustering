# steps/step3_optimizer.py
# ============================================================
# BƯỚC 3: TÌM K TỐI ƯU (Elbow + Silhouette)
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from utils.logger import PipelineLogger


class KOptimizer:
    """
    Tìm số cluster k tối ưu bằng Elbow Method và Silhouette Score.

    Attributes
    ----------
    k_range     : range — dải k cần thử
    output_dir  : str   — thư mục lưu ảnh
    results_    : dict  — {'k': [...], 'inertia': [...], 'silhouette': [...]}
    best_k_     : int   — k được chọn
    """

    def __init__(self, k_range=range(2, 10), output_dir: str = "outputs",
                 silhouette_sample_size: int = 10_000):
        self.k_range = k_range
        self.output_dir = output_dir
        self.silhouette_sample_size = silhouette_sample_size
        self.results_ = {"k": [], "inertia": [], "silhouette": []}
        self.best_k_ = None
        self._logger = PipelineLogger()

    # ----------------------------------------------------------
    def find(self, X) -> int:
        """Chạy Elbow + Silhouette, vẽ biểu đồ, trả về best_k."""
        self._logger.section("BƯỚC 3: TÌM k TỐI ƯU")
        self._compute(X)
        self._plot()
        self._logger.info(f"k tốt nhất (Silhouette): {self.best_k_}")
        return self.best_k_

    # ----------------------------------------------------------
    def _compute(self, X):
        print(f"  {'k':>3}  {'Inertia':>12}  {'Silhouette':>12}")
        print(f"  {'-'*3}  {'-'*12}  {'-'*12}")
        if len(X) > self.silhouette_sample_size:
            self._logger.info(
                f"Silhouette tính trên sample {self.silhouette_sample_size:,}/{len(X):,} dòng "
                "để tránh O(n^2)."
            )

        for k in self.k_range:
            km = MiniBatchKMeans(
                n_clusters=k,
                random_state=42,
                n_init=10,
                batch_size=8192,
            )
            labels = km.fit_predict(X)
            sample_size = min(self.silhouette_sample_size, len(X))
            sil = silhouette_score(
                X,
                labels,
                sample_size=sample_size,
                random_state=42,
            )
            self.results_["k"].append(k)
            self.results_["inertia"].append(km.inertia_)
            self.results_["silhouette"].append(sil)
            print(f"  {k:>3}  {km.inertia_:>12,.0f}  {sil:>12.4f}", flush=True)

        best_idx    = int(np.argmax(self.results_["silhouette"]))
        self.best_k_ = self.results_["k"][best_idx]

    def _plot(self):
        os.makedirs(self.output_dir, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(self.results_["k"], self.results_["inertia"], "o-", color="#4C72B0")
        axes[0].axvline(self.best_k_, color="red", linestyle="--", alpha=0.5, label=f"k={self.best_k_}")
        axes[0].set(title="Elbow Method", xlabel="Số cluster k", ylabel="Inertia (SSE)")
        axes[0].legend(); axes[0].grid(alpha=0.3)

        axes[1].plot(self.results_["k"], self.results_["silhouette"], "o-", color="#DD8452")
        axes[1].axvline(self.best_k_, color="red", linestyle="--", alpha=0.5, label=f"k={self.best_k_}")
        axes[1].set(title="Silhouette Score", xlabel="Số cluster k", ylabel="Silhouette")
        axes[1].legend(); axes[1].grid(alpha=0.3)

        plt.tight_layout()
        path = os.path.join(self.output_dir, "01_optimal_k.png")
        plt.savefig(path, bbox_inches="tight", dpi=120)
        plt.close()
        self._logger.info(f"Đã lưu: {path}")

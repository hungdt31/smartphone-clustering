# steps/step5_visualizer.py
# ============================================================
# BƯỚC 5: TRỰC QUAN HÓA KẾT QUẢ
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage
from utils.logger import PipelineLogger


class BasePlot:
    """Base class cho từng loại biểu đồ."""

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        self._logger    = PipelineLogger()
        os.makedirs(output_dir, exist_ok=True)

    def _save(self, filename: str):
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, bbox_inches="tight", dpi=120)
        plt.close()
        self._logger.info(f"Đã lưu: {path}")


# ----------------------------------------------------------

class ScatterPlot(BasePlot):
    """PCA 2D scatter — so sánh 3 phương pháp."""

    def plot(self, X, labels_dict: dict, max_points: int = 100_000):
        if len(X) > max_points:
            rng = np.random.default_rng(42)
            idx = np.sort(rng.choice(len(X), size=max_points, replace=False))
            X_plot = X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]
            labels_plot = {name: labels[idx] for name, labels in labels_dict.items()}
            self._logger.info(f"PCA scatter dùng sample {max_points:,}/{len(X):,} điểm để vẽ nhanh.")
        else:
            X_plot = X
            labels_plot = labels_dict

        pca     = PCA(n_components=2, random_state=42)
        X_2d    = pca.fit_transform(X_plot)
        var_exp = pca.explained_variance_ratio_.sum() * 100

        methods = list(labels_plot.items())
        fig, axes = plt.subplots(1, len(methods), figsize=(7 * len(methods), 5))
        if len(methods) == 1:
            axes = [axes]

        palette = sns.color_palette("tab10")
        for ax, (name, labels) in zip(axes, methods):
            for cl in sorted(set(labels)):
                mask  = labels == cl
                color = "#aaaaaa" if cl == -1 else palette[cl % len(palette)]
                lbl   = "Noise" if cl == -1 else f"Cluster {cl}"
                ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                           c=[color], s=18, alpha=0.7, label=lbl)
            ax.set_title(f"{name.capitalize()}\n(PCA — {var_exp:.0f}% var)")
            ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
            ax.legend(markerscale=1.5, fontsize=8)
            ax.grid(alpha=0.2)

        plt.tight_layout()
        self._save("02_cluster_scatter.png")


# ----------------------------------------------------------

class DendrogramPlot(BasePlot):
    """Dendrogram cho Hierarchical clustering."""

    def plot(self, X, n_sample: int = 200):
        idx = np.random.choice(len(X), min(n_sample, len(X)), replace=False)
        X_s = X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]
        Z   = scipy_linkage(X_s, method="ward")

        plt.figure(figsize=(14, 5))
        dendrogram(Z, truncate_mode="lastp", p=30,
                   leaf_rotation=90,
                   color_threshold=0.7 * max(Z[:, 2]))
        plt.title(f"Dendrogram (Ward) — sample {len(idx)} điểm")
        plt.xlabel("Điểm dữ liệu")
        plt.ylabel("Khoảng cách")
        plt.tight_layout()
        self._save("03_dendrogram.png")


# ----------------------------------------------------------

class BoxPlot(BasePlot):
    """Boxplot phân phối features theo cluster."""

    _SHOW_COLS = ["price", "ram_capacity", "battery_capacity", "internal_memory"]

    def plot(self, df_orig: pd.DataFrame, labels: np.ndarray):
        cols = [c for c in self._SHOW_COLS if c in df_orig.columns]
        if not cols:
            self._logger.warn("Không có cột phù hợp để vẽ boxplot")
            return

        df_plot = df_orig.copy()
        df_plot["cluster"] = labels

        fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 5))
        if len(cols) == 1:
            axes = [axes]

        for ax, col in zip(axes, cols):
            df_plot.boxplot(column=col, by="cluster", ax=ax,
                            patch_artist=True, grid=False)
            ax.set_title(col)
            ax.set_xlabel("Cluster")

        plt.suptitle("Phân phối features theo cluster (K-Means)")
        plt.tight_layout()
        self._save("04_boxplots.png")


# ----------------------------------------------------------

class HeatmapPlot(BasePlot):
    """Heatmap profile trung bình từng cluster."""

    _HEAT_COLS = [
        "price", "ram_capacity", "battery_capacity", "internal_memory",
        "processor_speed", "screen_size", "refresh_rate",
        "primary_camera_rear", "num_rear_cameras",
    ]

    def plot(self, df_orig: pd.DataFrame, labels: np.ndarray):
        cols = [c for c in self._HEAT_COLS if c in df_orig.columns]
        if not cols:
            return

        df_heat = df_orig[cols].copy()
        df_heat["cluster"] = labels
        means     = df_heat.groupby("cluster").mean()
        means_norm = (means - means.min()) / (means.max() - means.min() + 1e-8)

        plt.figure(figsize=(12, 4))
        sns.heatmap(means_norm.T, annot=means.T.round(0), fmt=".0f",
                    cmap="YlOrRd", linewidths=0.5,
                    cbar_kws={"label": "Normalized [0-1]"})
        plt.title("Cluster Profile — Giá trị trung bình (K-Means)")
        plt.xlabel("Cluster")
        plt.tight_layout()
        self._save("05_cluster_heatmap.png")


# ----------------------------------------------------------

class Visualizer:
    """
    Facade — gọi tất cả các plot.

    Attributes
    ----------
    output_dir : str — thư mục lưu ảnh
    """

    def __init__(self, output_dir: str = "outputs"):
        self._scatter   = ScatterPlot(output_dir)
        self._dendro    = DendrogramPlot(output_dir)
        self._box       = BoxPlot(output_dir)
        self._heatmap   = HeatmapPlot(output_dir)
        self._logger    = PipelineLogger()

    def plot_all(self, X, df_orig: pd.DataFrame, clusterer) -> None:
        self._logger.section("BƯỚC 5: TRỰC QUAN HÓA")
        self._scatter.plot(X, clusterer.labels_)
        self._dendro.plot(X)
        self._box.plot(df_orig, clusterer.labels_["kmeans"])
        self._heatmap.plot(df_orig, clusterer.labels_["kmeans"])

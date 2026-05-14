# steps/step6_analyzer.py
# ============================================================
# BƯỚC 6: PHÂN TÍCH & ĐẶT TÊN CLUSTER
# ============================================================

import os
import numpy as np
import pandas as pd
from utils.logger import PipelineLogger


class ClusterAnalyzer:
    """
    Phân tích ý nghĩa từng cluster sau khi đã có labels.

    Thực hiện:
    - Thống kê mean/median từng feature theo cluster
    - Phân phối brand trong mỗi cluster
    - Tự động gợi ý tên cluster dựa vào price trung bình
    - Xuất CSV kết quả

    Attributes
    ----------
    output_dir   : str
    df_result_   : DataFrame gốc + cột 'cluster' + 'cluster_name'
    cluster_names_: dict {cluster_id: tên gợi ý}
    """

    _TIER_NAMES  = ["Budget", "Mid-range", "Upper-mid", "Premium", "Flagship"]
    _SUMMARY_COLS = [
        "price", "ram_capacity", "battery_capacity",
        "internal_memory", "processor_speed", "has_5g",
    ]

    def __init__(self, output_dir: str = "outputs"):
        self.output_dir    = output_dir
        self._logger       = PipelineLogger()
        self.df_result_    = None
        self.cluster_names_= {}

    # ----------------------------------------------------------
    def analyze(self, df_orig: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
        self._logger.section("BƯỚC 6: PHÂN TÍCH CLUSTER (K-Means)")

        df = df_orig.copy()
        df["cluster"] = labels

        self._print_summary(df)
        self._print_brand_distribution(df)
        self._name_clusters(df)
        df["cluster_name"] = df["cluster"].map(self.cluster_names_)

        self.df_result_ = df
        self._save(df)
        return df

    # ----------------------------------------------------------
    def _print_summary(self, df: pd.DataFrame):
        cols = [c for c in self._SUMMARY_COLS if c in df.columns]
        summary = df.groupby("cluster")[cols].agg(["mean", "median"])
        print("\n  --- Thống kê theo cluster ---")
        print(summary.round(2).to_string())

    def _print_brand_distribution(self, df: pd.DataFrame):
        if "brand_name" not in df.columns:
            return
        print("\n  --- Top brands theo cluster ---")
        brand_dist = (
            df.groupby(["cluster", "brand_name"])
            .size()
            .reset_index(name="count")
            .sort_values(["cluster", "count"], ascending=[True, False])
        )
        for cl in sorted(df["cluster"].unique()):
            top    = brand_dist[brand_dist["cluster"] == cl].head(5)
            brands = ", ".join(
                f"{r['brand_name']}({r['count']})" for _, r in top.iterrows()
            )
            self._logger.kv(f"Cluster {cl}", brands)

    def _name_clusters(self, df: pd.DataFrame):
        if "price" not in df.columns:
            return
        price_mean = df.groupby("cluster")["price"].mean().sort_values()
        print("\n  --- Gợi ý tên cluster (theo price trung bình) ---")
        for i, (cl, price) in enumerate(price_mean.items()):
            name = self._TIER_NAMES[min(i, len(self._TIER_NAMES) - 1)]
            self.cluster_names_[cl] = name
            self._logger.kv(f"Cluster {cl} → {name}", f"avg price ≈ {price:,.0f}")

    def _save(self, df: pd.DataFrame):
        os.makedirs(self.output_dir, exist_ok=True)
        path = os.path.join(self.output_dir, "smartphones_clustered.csv")
        df.to_csv(path, index=False)
        self._logger.info(f"Kết quả đã lưu: {path}")

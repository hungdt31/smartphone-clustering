# steps/step7_evaluator.py
# ============================================================
# BƯỚC 7: ĐÁNH GIÁ & SO SÁNH CÁC PHƯƠNG PHÁP
# ============================================================

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score
from utils.logger import PipelineLogger


class Evaluator:
    """
    So sánh hiệu quả của các phương pháp clustering qua nhiều metrics.

    Metrics dùng (internal validation — không cần nhãn thật):
    - Silhouette Score  : [-1, 1]  → càng cao càng tốt
    - Davies-Bouldin    : [0, ∞)  → càng thấp càng tốt
    - Calinski-Harabasz : [0, ∞)  → càng cao càng tốt

    Attributes
    ----------
    report_ : pd.DataFrame — bảng so sánh các phương pháp
    """

    def __init__(self, silhouette_sample_size: int = 10_000):
        self._logger = PipelineLogger()
        self.report_ = None
        self.silhouette_sample_size = silhouette_sample_size

    # ----------------------------------------------------------
    def compare(self, X, labels_dict: dict) -> pd.DataFrame:
        """
        So sánh tất cả phương pháp trong labels_dict.

        Parameters
        ----------
        X           : array-like — dữ liệu đã scale
        labels_dict : {'kmeans': ndarray, 'hierarchical': ndarray, ...}
        """
        self._logger.section("BƯỚC 7: SO SÁNH CÁC PHƯƠNG PHÁP")
        rows = []
        for name, labels in labels_dict.items():
            rows.append(self._evaluate_one(X, labels, name))

        self.report_ = pd.DataFrame(rows).set_index("Phương pháp")
        print("\n" + self.report_.to_string())
        self._print_legend()
        self._print_recommendation()
        return self.report_

    # ----------------------------------------------------------
    def _evaluate_one(self, X, labels: np.ndarray, name: str) -> dict:
        valid_mask = labels != -1
        X_v        = X[valid_mask] if isinstance(X, np.ndarray) else X.values[valid_mask]
        l_v        = labels[valid_mask]
        n_cl       = len(set(l_v))
        noise_pct  = (~valid_mask).sum() / len(labels) * 100

        sil, dbi, chi = "—", "—", "—"
        if n_cl >= 2:
            sample_size = min(self.silhouette_sample_size, len(l_v))
            sil = round(silhouette_score(X_v, l_v, sample_size=sample_size, random_state=42), 4)
            dbi = round(davies_bouldin_score(X_v, l_v), 4)
            try:
                from sklearn.metrics import calinski_harabasz_score
                chi = round(calinski_harabasz_score(X_v, l_v), 2)
            except Exception:
                pass

        return {
            "Phương pháp"        : name.capitalize(),
            "Số cluster"         : n_cl,
            "Noise %"            : f"{noise_pct:.1f}%",
            "Silhouette ↑"       : sil,
            "Davies-Bouldin ↓"   : dbi,
            "Calinski-Harabasz ↑": chi,
        }

    def _print_legend(self):
        print("\n  Ghi chú:")
        self._logger.kv("Silhouette ↑",        "gần 1 tốt, gần -1 xấu")
        self._logger.kv("Davies-Bouldin ↓",     "càng nhỏ càng tốt (min=0)")
        self._logger.kv("Calinski-Harabasz ↑",  "càng lớn càng tốt")

    def _print_recommendation(self):
        if self.report_ is None:
            return
        # Chỉ so sánh các dòng có giá trị số
        numeric = self.report_[self.report_["Silhouette ↑"] != "—"]
        if numeric.empty:
            return
        best = numeric["Silhouette ↑"].astype(float).idxmax()
        print()
        self._logger.info(f"Phương pháp tốt nhất theo Silhouette: {best}")

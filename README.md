# Smartphone Clustering Pipeline

Pipeline phân cụm smartphone theo quy trình khai phá dữ liệu 7 bước, áp dụng cho dataset **Smartphones Specification & Prices**:

https://www.kaggle.com/datasets/sharmajicoder/smartphones-specification-and-prices

Mục tiêu của project là nhóm các mẫu smartphone thành các phân khúc có đặc điểm giống nhau dựa trên giá, cấu hình, pin, màn hình, camera và các tính năng như 5G, sạc không dây, chống nước.

---

## Cấu trúc thư mục

```text
smartphone_clustering/
├── main.py                       ← Entry point
├── requirements.txt
├── data/
│   └── smartphones.csv           ← Đặt file CSV tải từ Kaggle vào đây
├── steps/
│   ├── step1_loader.py           ← B1: Load CSV theo chunk + EDA
│   ├── step2_preprocessor.py     ← B2: Chọn features, impute, z-score
│   ├── step3_optimizer.py        ← B3: Tìm k tối ưu bằng Elbow + Silhouette sample
│   ├── step4_clusterer.py        ← B4: MiniBatch K-Means, Hierarchical, DBSCAN
│   ├── step5_visualizer.py       ← B5: PCA scatter, dendrogram, boxplot, heatmap
│   ├── step6_analyzer.py         ← B6: Phân tích và đặt tên cluster
│   └── step7_evaluator.py        ← B7: So sánh metrics
├── utils/
│   └── logger.py                 ← Logger có màu + timestamp
├── report/                       ← Báo cáo LaTeX
└── outputs/                      ← Ảnh và CSV kết quả, tự tạo khi chạy
```

---

## Cài đặt

```bash
pip install -r requirements.txt
```

Sau đó tải dataset từ Kaggle và đặt file tại:

```text
data/smartphones.csv
```

---

## Chạy pipeline

Chạy với cấu hình mặc định:

```bash
python main.py
```

Cấu hình mặc định sẽ:

- Đọc toàn bộ CSV theo từng chunk `100000` dòng.
- Giữ toàn bộ dữ liệu đã load để chạy MiniBatch K-Means.
- Tính Silhouette trên sample `10000` dòng để tránh treo máy.
- Bỏ qua Hierarchical và DBSCAN nếu dữ liệu vượt `50000` dòng vì hai thuật toán này rất nặng với dataset 1 triệu dòng.

Chạy đầy đủ với tham số tường minh:

```bash
python main.py --file data/smartphones.csv \
               --k-min 2 --k-max 9 \
               --chunk-size 100000 \
               --max-rows 0 \
               --silhouette-sample 10000 \
               --heavy-method-max-rows 50000 \
               --dbscan-eps 1.5 \
               --dbscan-min 5 \
               --output-dir outputs
```

Chạy nhanh để test trên 100.000 dòng:

```bash
python main.py --max-rows 100000 --k-min 2 --k-max 5
```

Ép chạy một số cụm cụ thể, ví dụ `k = 5`:

```bash
python main.py --k-min 5 --k-max 5
```

Ép chạy Hierarchical/DBSCAN trên toàn bộ dữ liệu:

```bash
python main.py --heavy-method-max-rows 0
```

Không khuyến nghị dùng lệnh này với 1 triệu dòng nếu máy không đủ RAM/CPU.

---

## Features dùng để clustering

Các feature số được impute bằng median và chuẩn hóa z-score. Các feature nhị phân giữ ở dạng `0/1`.

Nhóm feature chính:

```text
price
ram_capacity
internal_memory
battery_capacity
screen_size
refresh_rate
primary_camera_rear
primary_camera_front
fast_charging
launch_year
gpu_score
cpu_score
screen_to_body_ratio
colors_available
warranty_years
bluetooth_version
weight_g
thickness_mm
has_5g
dual_sim
expandable_storage
water_resistance
wireless_charging
fingerprint_sensor
face_unlock
```

Các cột text/categorical như `brand_name`, `model_name`, `os`, `chipset`, `display_type`, `camera_setup` không đưa trực tiếp vào K-Means. Chúng được dùng để diễn giải cụm sau khi phân cụm, ví dụ phân tích top brand theo cluster.

---

## Output

| File | Mô tả |
|------|-------|
| `outputs/01_optimal_k.png` | Elbow + Silhouette để chọn k |
| `outputs/02_cluster_scatter.png` | PCA 2D scatter của các cụm |
| `outputs/03_dendrogram.png` | Dendrogram trên sample |
| `outputs/04_boxplots.png` | Phân phối price/RAM/pin/bộ nhớ theo cluster |
| `outputs/05_cluster_heatmap.png` | Profile trung bình từng cluster |
| `outputs/smartphones_clustered.csv` | Dữ liệu gốc + `cluster` + `cluster_name` |

---

## Ý nghĩa kết quả

Kết quả clustering giúp phát hiện các phân khúc smartphone tự nhiên trong dữ liệu.

Ví dụ với `k = 2`, pipeline có thể tách:

```text
Cluster 0: giá thấp hơn, RAM thấp hơn, nhiều hãng phổ thông
Cluster 1: giá cao hơn, RAM cao hơn, tập trung nhiều hãng cao cấp
```

Với `k = 4` hoặc `k = 5`, các cụm có thể được diễn giải thành:

```text
Budget
Mid-range
Upper-mid
Premium
Flagship
```

Tên cụm được gợi ý dựa trên giá trung bình của từng cluster.

---

## Báo cáo LaTeX

Báo cáo nằm trong thư mục:

```text
report/
```

Biên dịch bằng XeLaTeX:

```bash
cd report
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

Hoặc dùng `latexmk`:

```bash
cd report
latexmk -xelatex main.tex
```

---

## Ghi chú hiệu năng

Với 1 triệu dòng:

- MiniBatch K-Means phù hợp hơn K-Means thường.
- Silhouette không nên tính trên toàn bộ dữ liệu vì chi phí gần bậc hai theo số dòng.
- Hierarchical Clustering gần như không thực tế nếu chạy toàn bộ 1 triệu dòng.
- DBSCAN cũng có thể rất tốn RAM vì phải tìm lân cận cho từng điểm.

Vì vậy pipeline ưu tiên chạy K-Means trên toàn bộ dữ liệu, còn các phép tính trực quan/đánh giá nặng sẽ dùng sample hoặc có giới hạn an toàn.

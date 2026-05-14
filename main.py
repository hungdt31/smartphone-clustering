# ============================================================
# MAIN ENTRY POINT
# Chạy: python main.py --file data/smartphones.csv
# ============================================================

import argparse
from steps.step1_loader      import DataLoader
from steps.step2_preprocessor import Preprocessor
from steps.step3_optimizer   import KOptimizer
from steps.step4_clusterer   import Clusterer
from steps.step5_visualizer  import Visualizer
from steps.step6_analyzer    import ClusterAnalyzer
from steps.step7_evaluator   import Evaluator
from utils.logger            import PipelineLogger


def parse_args():
    parser = argparse.ArgumentParser(description="Smartphone Clustering Pipeline")
    parser.add_argument("--file",       default="data/smartphones.csv", help="Đường dẫn CSV")
    parser.add_argument("--k-min",      type=int, default=2,   help="k tối thiểu")
    parser.add_argument("--k-max",      type=int, default=9,   help="k tối đa")
    parser.add_argument("--dbscan-eps", type=float, default=1.5)
    parser.add_argument("--dbscan-min", type=int,   default=5)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--chunk-size", type=int, default=100_000,
                        help="Số dòng đọc mỗi chunk khi load CSV")
    parser.add_argument("--max-rows", type=int, default=0,
                        help="Số dòng tối đa giữ lại trong RAM; 0 = đọc toàn bộ file theo chunk")
    parser.add_argument("--silhouette-sample", type=int, default=10_000,
                        help="Số dòng sample để tính Silhouette, tránh O(n^2) trên dataset lớn")
    parser.add_argument("--heavy-method-max-rows", type=int, default=50_000,
                        help="Giới hạn dòng cho Hierarchical/DBSCAN; 0 = chạy các method này trên toàn bộ dữ liệu")
    return parser.parse_args()


def main():
    args   = parse_args()
    logger = PipelineLogger()

    logger.section("SMARTPHONE CLUSTERING PIPELINE")

    # B1: Load
    max_rows = None if args.max_rows == 0 else args.max_rows
    loader = DataLoader(filepath=args.file,
                        chunksize=args.chunk_size,
                        max_rows=max_rows)
    df     = loader.load()
    loader.explore()

    # B2: Preprocess
    preprocessor = Preprocessor()
    X_scaled     = preprocessor.fit_transform(df)

    # B3: Tìm k tối ưu
    optimizer = KOptimizer(k_range=range(args.k_min, args.k_max + 1),
                           output_dir=args.output_dir,
                           silhouette_sample_size=args.silhouette_sample)
    best_k    = optimizer.find(X_scaled)

    # B4: Chạy clustering
    clusterer = Clusterer(k=best_k,
                          dbscan_eps=args.dbscan_eps,
                          dbscan_min_samples=args.dbscan_min,
                          silhouette_sample_size=args.silhouette_sample,
                          heavy_method_max_rows=None if args.heavy_method_max_rows == 0 else args.heavy_method_max_rows)
    clusterer.fit_all(X_scaled)

    # B5: Trực quan hóa
    visualizer = Visualizer(output_dir=args.output_dir)
    visualizer.plot_all(X_scaled, df, clusterer)

    # B6: Phân tích
    analyzer = ClusterAnalyzer(output_dir=args.output_dir)
    analyzer.analyze(df, clusterer.labels_["kmeans"])

    # B7: Đánh giá & so sánh
    evaluator = Evaluator(silhouette_sample_size=args.silhouette_sample)
    evaluator.compare(X_scaled, clusterer.labels_)

    logger.section("PIPELINE HOÀN TẤT")
    logger.info(f"Outputs đã lưu vào thư mục: {args.output_dir}/")


if __name__ == "__main__":
    main()

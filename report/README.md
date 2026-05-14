# LaTeX report

File chính: `main.tex`

Nội dung báo cáo được tách trong thư mục `sections/`:

- `01_mo_dau.tex`: bối cảnh, đặt vấn đề, giải pháp, phạm vi đề tài, ý nghĩa
- `02_du_lieu.tex`: mô tả dữ liệu
- `03_phuong_phap.tex`: tiền xử lý và thuật toán
- `04_thiet_ke_chuong_trinh.tex`: thiết kế pipeline
- `05_ket_qua_thuc_nghiem.tex`: hình ảnh kết quả
- `06_danh_gia_nhan_xet.tex`: đánh giá và nhận xét
- `07_ket_luan.tex`: kết luận

## Biên dịch

Báo cáo dùng tiếng Việt với `fontspec` và `polyglossia`, nên hãy biên dịch bằng XeLaTeX:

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

## Sinh hình kết quả

Trước khi biên dịch bản báo cáo cuối, chạy pipeline ở thư mục gốc:

```bash
python main.py
```

Các hình trong `../outputs/` sẽ được tự động chèn vào báo cáo nếu tồn tại.

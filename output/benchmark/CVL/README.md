# Kết quả benchmark CVL

Phiên Kaggle `cvl-benchmark-20261205T053651109892Z-ee05f1f6` đánh giá 5 checkpoint huấn luyện trên IAM (dataset checkpoint v13) trên 95.494 ảnh CVL tiếng Anh mỗi model. Tập đánh giá gồm 10.980 ảnh dòng và 84.514 ảnh từ. Phần Faust tiếng Đức đã được loại.

| Model | CER (%) | WER (%) |
|---|---:|---:|
| M1 | 22,72 | 61,51 |
| M2 | 30,20 | 71,30 |
| M3 | 41,45 | 100,30 |
| M4-global | 38,47 | 95,47 |
| M4-local | 34,98 | 86,95 |

Phiên Kaggle đã ghi đủ 477.470 dự đoán nhưng đánh dấu `incomplete` vì bước tổng hợp yêu cầu 20 dòng theo nhóm, trong khi 5 model × 2 nhóm CVL chỉ tạo 10 dòng. Hai bảng dưới đây được khôi phục trên CPU từ dự đoán gốc, không chạy lại inference.

- [summary.csv](summary.csv) chứa 5 dòng tổng thể.
- [summary_by_group.csv](summary_by_group.csv) chứa 10 dòng theo nhóm `line` và `word`.
- `predictions.csv.partial.gz`, `coverage.csv.gz` và `eligible_samples.csv.gz` chứa dữ liệu CSV nén. SHA-256 sau giải nén khớp [manifest gốc](run_manifest.json).
- [failure_report.json](failure_report.json) lưu lỗi của phiên Kaggle. Báo cáo preflight, coverage và chính sách văn bản tham chiếu cũng được lưu cùng thư mục.

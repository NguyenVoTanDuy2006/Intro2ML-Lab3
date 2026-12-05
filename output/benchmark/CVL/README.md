# Benchmark CVL 1.1

CVL 1.1 là bộ dữ liệu chữ viết tay của 310 người tham gia. Người viết chép các đoạn văn mẫu. **Phạm vi báo cáo Lab 3 chỉ gồm ảnh dòng tiếng Anh (`line`)**, dùng để đánh giá các checkpoint đã huấn luyện trên IAM khi áp dụng sang CVL.

| Thống kê tập dòng dùng để báo cáo | Số lượng |
|---|---:|
| Ảnh dòng tiếng Anh đủ điều kiện | 10.980 |
| Ảnh từ split CVL `train` | 1.396 |
| Ảnh từ split CVL `test` | 9.584 |
| Ký tự tham chiếu | 470.842 |
| Từ tham chiếu | 84.514 |
| Dự đoán trên 5 model | 54.900 |

Hai split gốc của CVL đều được dùng để đánh giá. Các checkpoint lấy từ bộ IAM v13 và không được huấn luyện trên các ảnh CVL trong phiên này. Phần *Faust* tiếng Đức được loại. Ảnh được chuyển sang thang xám, thu nhỏ nếu vượt khung và padding về khung rộng 1.751 × cao 124 px.

## Kết quả trên ảnh dòng

| Model | CER (%) | WER (%) |
|---|---:|---:|
| M1 | 18,43 | 55,19 |
| M2 | 17,52 | 51,92 |
| M3 | **17,29** | 51,53 |
| M4-global | 17,37 | 51,79 |
| M4-local | 17,39 | **51,49** |

Dùng [summary_line.csv](summary_line.csv) để trích kết quả báo cáo. Mỗi model được tính trên cùng 10.980 ảnh dòng.

## Lưu vết phiên Kaggle

Phiên `cvl-benchmark-20261205T053651109892Z-ee05f1f6` đã chạy trên cả 10.980 ảnh dòng và 84.514 ảnh từ mỗi model, ghi đủ 477.470 dự đoán. Kaggle đánh dấu phiên `incomplete` vì bước tổng hợp yêu cầu 20 dòng theo nhóm, trong khi 5 model × 2 nhóm chỉ tạo 10 dòng. Các bảng được khôi phục trên CPU từ dự đoán gốc.

- [summary.csv](summary.csv) gộp cả ảnh dòng và ảnh từ. [summary_by_group.csv](summary_by_group.csv) lưu cả hai nhóm để đối chiếu.
- `predictions.csv.partial.gz`, `coverage.csv.gz` và `eligible_samples.csv.gz` giữ dữ liệu của cả phiên. SHA-256 sau giải nén khớp [manifest gốc](run_manifest.json).
- [coverage_report.json](coverage_report.json) ghi số lượng mẫu theo nhóm. [failure_report.json](failure_report.json) ghi lỗi của phiên Kaggle.

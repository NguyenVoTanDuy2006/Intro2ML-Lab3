# Kết quả và checkpoint

| Thư mục | Nội dung | Git |
|---|---|---|
| `benchmark/IAM/` | Kết quả IAM test của M1–M4: `summary.csv`, `predictions.csv`, `run_manifest.json`, `preflight_report.json` | Có track |
| `baseline/M1/` | Lịch sử train và run manifest của M1 (bộ checkpoint tải về không có hai file này) | Có track |
| `checkpoints/` | Bộ checkpoint IAM tải từ Kaggle: M1, M2, M3, SEN, M4-global, M4-local | `*.pt` bị bỏ qua; JSON và checksum commit được |

Run benchmark IAM hiện tại: `iam-benchmark-20261202T144202294355Z-f6ae650c`, hoàn tất ngày 02/12/2026.

## Benchmark dataset mới (đang chờ)

Sau khi chạy `notebook/HETR/benchmark-handwriting-collection.ipynb` với `MODE = "benchmark"`, chép thư mục run vào `benchmark/CVL-Washington/`. Cần tối thiểu `summary.csv`, `summary_by_group.csv`, `run_manifest.json`, `coverage_report.json`, `reference_policy.json` và `predictions.csv`.

## Kiểm tra checkpoint

```bash
cd output/checkpoints
sha256sum -c --ignore-missing SHA256SUMS.txt
```

`SHA256SUMS.txt` còn liệt kê `dataset-metadata.json` của Kaggle, file này không có trong bản tải về. Không sửa các file trong `checkpoints/`, kể cả `README.md` của bộ tải về, vì chúng được tính checksum.

Các snapshot checkpoint cũ (`training-runs/`) có trong lịch sử Git đến commit `5cdb55c`.

# Lab 03: Fast Writer Adaptation cho nhận dạng chữ viết tay

Đồ án môn Machine Learning: nghiên cứu và tái lập bài báo

> Zi-Rui Wang, Jun Du. *Fast writer adaptation with style extractor network for handwritten text recognition.* Neural Networks 147 (2022), 42–52. <https://doi.org/10.1016/j.neunet.2021.12.002>

Một mạng trích phong cách người viết (**SEN**) được huấn luyện để nhận diện người viết. Đặc trưng phong cách của nó sau đó được đưa vào mạng nhận dạng (CNN + BiLSTM + CTC) dưới dạng bias cho các lớp convolution đầu, để mô hình thích nghi ngay trên từng dòng chữ.

- Đề bài: [`requirement/Lab03.pdf`](requirement/Lab03.pdf)
- Bài báo: [`requirement/`](requirement/)
- Code tham khảo: <https://github.com/Wukong90/Fast-Writer-Adaptation> (submodule, commit `5e868b55`)

## Trạng thái

| Hạng mục | Trạng thái |
|---|---|
| Tái lập trên IAM (tiếng Anh, HETR) | Đã train và benchmark |
| Đánh giá trên dataset mới (CVL + WashingtonDB) | **Đang chờ kết quả benchmark** |
| Nhánh tiếng Trung (CASIA, HCTR) | Đã viết code, **chưa train và đánh giá trên dữ liệu thật** |

## Kết quả trên IAM

| Ký hiệu | Mô hình |
|---|---|
| M1 | Baseline: CNN + 2 BiLSTM + CTC |
| M2 | M1 + HAM (hybrid attention) |
| M3 | M2 + ghép đặc trưng visual và context |
| M4-global | M3 + SEN, chỉ dùng phong cách toàn cục |
| M4-local | M3 + SEN, thêm phong cách cục bộ (Connection 2, τ=3) |

CER / WER tính bằng %. Cột "Paper" là Bảng 6 của bài báo.

| Mô hình | Validation1 (747 dòng) | Paper | Test (1.480 dòng) | Paper |
|---|---|---|---|---|
| M1 | 5,45 / 20,29 | 5,29 / 19,83 | 6,54 / 22,24 | 6,39 / 22,03 |
| M2 | 4,72 / 18,18 | 4,72 / 18,02 | 5,90 / 20,22 | 5,64 / 20,39 |
| M3 | 4,60 / 17,64 | 4,58 / 17,40 | 5,53 / 18,96 | 5,50 / 19,50 |
| M4-global | 4,42 / 17,00 | 4,40 / 16,60 | 5,49 / 18,77 | 5,30 / 18,50 |
| M4-local | 4,45 / 16,77 | 4,40 / 16,60 | 5,32 / 18,36 | 5,30 / 18,50 |

Số liệu test lấy từ [`output/benchmark/IAM/summary.csv`](output/benchmark/IAM/summary.csv).

Cách đọc kết quả:

- Test lệch Bảng 6 tối đa 0,26 điểm % CER và 0,54 điểm % WER.
- Theo quy tắc chọn bằng validation1 CER, M4-global đứng trước M4-local. Không chọn mô hình dựa trên điểm test.
- Bootstrap theo trang trên test: mức giảm CER của M4-global so với M3 chưa khác 0 một cách đáng tin cậy; của M4-local chỉ hơn sát ngưỡng.
- Phong cách cục bộ và Connection 2 là phương pháp **trong bài báo** (mục 3.2, Hình 5) mà code IAM của tác giả không có. Đây không phải cải tiến mới của nhóm.

## Cấu trúc thư mục

```text
├── notebook/
│   ├── HETR/          # IAM: train OCR, SEN, FWA và benchmark (archive/ là notebook cũ)
│   └── HCTR/          # CASIA: notebook 01–06 dùng package src/lab3/chinese
├── src/lab3/chinese/  # Pipeline tiếng Trung: dữ liệu, GMM–HMM/PHMM, CNN, SEN, FAST, đánh giá
├── configs/chinese/   # Profile smoke, preflight, pilot, full
├── scripts/           # Đóng gói source tiếng Trung và dataset CVL cho Kaggle
├── data/              # Mô tả và manifest dataset (ảnh không commit)
├── output/            # Kết quả benchmark và checkpoint, xem output/README.md
├── docs/              # Kế hoạch, audit, đặc tả, xem docs/README.md
├── specs/             # Đặc tả Spec Kit (lịch sử)
├── requirement/       # Đề bài và bài báo
└── external/          # Submodule code tác giả
```

## Cài đặt

Yêu cầu Python ≥ 3.12 và [uv](https://docs.astral.sh/uv/).

```bash
git clone <URL-repo>
cd <thư-mục-repo>
git submodule update --init      # code tác giả, kèm split và dữ liệu IAM (dung lượng lớn)
uv sync
```

Các notebook IAM chạy trên **Kaggle với 2 GPU Tesla T4** và dùng thư viện cài sẵn của Kaggle. Môi trường của lần benchmark 02/12/2026:

| Thành phần | Phiên bản |
|---|---|
| Python | 3.13.16 |
| PyTorch / CUDA | 2.11.0 / 13.0 |
| NumPy | 2.1.3 |
| Pillow | 13.0.0 |
| scikit-image | 0.25.2 |

## Dữ liệu

| Dataset | Dùng cho | Nguồn chính thức | Điều khoản |
|---|---|---|---|
| IAM | Train và test HETR | <https://fki.tic.heia-fr.ch/databases/iam-handwriting-database> | Nghiên cứu phi thương mại, cần đăng ký |
| CVL 1.1 | Dataset mới | <https://cvl.tuwien.ac.at/research/cvl-databases/an-off-line-database-for-writer-retrieval-writer-identification-and-word-spotting/> | CC BY-NC 3.0 |
| WashingtonDB 1.0 | Dataset mới | <https://fki.tic.heia-fr.ch/databases/washington-database> | Nghiên cứu và giảng dạy phi thương mại |
| CASIA-HWDB, ICDAR 2013 | HCTR | <https://nlpr.ia.ac.cn/databases/handwriting/Download.html> | Theo thỏa thuận của CASIA |

Notebook IAM cần một thư mục gồm `lines/`, `lines.txt`, `forms.txt` và các file split; đặt `IAM_ROOT` nếu notebook không tự tìm được. Cấu trúc bộ CVL + WashingtonDB mô tả tại [`data/newDataset/README.md`](data/newDataset/README.md).

Split IAM (bỏ các dòng `err` trong `lines.txt`):

| Split | Số dòng gốc | Số dòng dùng | Người viết |
|---|---:|---:|---:|
| Train | 6.161 | 5.419 | 283 |
| Validation1 | 900 | 747 | 46 |
| Validation2 | 940 | 792 | 43 |
| Test | 1.861 | 1.480 | 128 |
| SEN train / holdout (tách từ train) | 5.661 / 500 | 4.970 / 448¹ | 283 |

¹ Holdout còn 449 dòng sau khi bỏ `err`; loại thêm `a01-011x-08` theo bộ lọc người viết của SEN.

## Checkpoint

Đặt bộ checkpoint vào `output/checkpoints/`:

```text
output/checkpoints/
├── checkpoint_index.json, SHA256SUMS.txt
├── M1/ M2/ M3/ SEN/          # best.pt + metadata
└── M4/global/  M4/local/     # best.pt, last.pt, history.json, run_manifest.json
```

- Kaggle dataset: `nvtd1796/iam-fast-fwa-checkpoints`, version 13 (riêng tư).
- Link công khai cho người chấm: **TODO**. Cần bổ sung trước khi nộp.

## Tái lập kết quả IAM

### 1. Đánh giá checkpoint có sẵn

Notebook [`benchmark-iam-ocr.ipynb`](notebook/HETR/benchmark-iam-ocr.ipynb):

1. Gắn bộ checkpoint và IAM vào Kaggle, bật 2 GPU T4. Nếu cần, đặt `CHECKPOINT_ROOT` và `IAM_ROOT`.
2. Chạy với `MODE = "preflight"` để kiểm tra hash, contract và forward của 5 mô hình.
3. Đổi `MODE = "benchmark"` để tính CER/WER trên IAM test.

### 2. Train lại từ đầu

Seed 42, ảnh 124×1751, RMSProp 0,0005, tối đa 400 epoch.

| Bước | Notebook | Thiết lập chính |
|---|---|---|
| M1, M2, M3 | [`train-ocr.ipynb`](notebook/HETR/train-ocr.ipynb) | `VARIANT`; 1 GPU, batch 20; dừng sớm sau 60 epoch không giảm validation CER |
| SEN | [`train-sen.ipynb`](notebook/HETR/train-sen.ipynb) | 2 GPU, batch 64; chọn theo top-1 trên holdout |
| M4 | [`train-fwa.ipynb`](notebook/HETR/train-fwa.ipynb) | `STYLE_VARIANT` = `global` hoặc `connection2_tau3`; DDP 2 GPU, batch 16 |

- Chạy theo thứ tự `MODE = "smoke"` → `"preflight"` → `"train"`. Riêng `train-fwa.ipynb` đang để mặc định `"train"`, hãy đổi trước khi chạy lần đầu.
- `train-fwa.ipynb` tìm `M3_best.pt` và `SEN_best.pt` trong dataset `iam-fast-english-checkpoints`. Nếu dùng bộ `output/checkpoints/`, sửa `M3_CHECKPOINT` và `SEN_CHECKPOINT`.
- Session Kaggle có giới hạn thời gian; gắn output cũ làm input và để `RESUME = "auto"`.
- Checkpoint chọn bằng validation1 CER, hòa thì xét WER. Test chỉ chạy khi bật `RUN_FINAL_TEST` sau khi đã khóa checkpoint.

> **Chưa tái lập trọn vẹn được M4.** Hai checkpoint M4 cuối được fine-tune từ lần chạy trước (epoch 119 và 19) và có hiệu chỉnh BatchNorm trước validation. Notebook thực hiện bước đó chưa có trong repo; cấu hình chỉ còn trong `run_manifest.json` của từng mô hình. Train lại bằng `train-fwa.ipynb` có thể cho số khác.

Chi tiết từng notebook: [`notebook/HETR/README.md`](notebook/HETR/README.md).

### 3. Dataset mới

[`benchmark-handwriting-collection.ipynb`](notebook/HETR/benchmark-handwriting-collection.ipynb) đánh giá 5 checkpoint trên CVL + WashingtonDB, không train thêm. Gắn checkpoint (version 13) và dataset `nvtd1796/lab3-handwriting-recognition-collection`, chạy `preflight` rồi `benchmark`.

Kết quả: **đang chờ**. Số liệu trên dataset này không so trực tiếp được với IAM hay với bài báo.

## Khác biệt so với bài báo

| Nội dung | Triển khai của nhóm |
|---|---|
| Số epoch M1–M3 | Dừng sớm ở epoch 252, 213, 282 (paper: 400) |
| Huấn luyện M4 | DDP 2 GPU, batch 16; cập nhật cả recognizer, SEN encoder và bridge; khởi tạo từ lần chạy trước; hiệu chỉnh BatchNorm |
| τ cho M4-local | τ = 3, lấy từ thí nghiệm CASIA; phần IAM của paper không nêu |
| Lọc dữ liệu | Bỏ dòng `err`; paper liệt kê kích thước split trước lọc |
| SEN | 4 khối convolution `[16, 32, 64, 128]` + 1 BiLSTM, không BatchNorm |
| Số lần chạy | Một seed (42) |

## Nhánh tiếng Trung (HCTR)

```bash
uv sync --extra chinese-notebooks     # thêm --extra chinese-neural nếu cần PyTorch
uv run python scripts/package_chinese_dataset.py   # gói source cho Kaggle, cần PyTorch
```

Chạy notebook `01`–`06` trong [`notebook/HCTR/`](notebook/HCTR/README.md), bắt đầu với profile `smoke`. Full training bị khóa cho đến khi báo cáo pilot được duyệt. Hiện chưa có CER nào trên dữ liệu thật. Unit test của nhánh này đã bị gỡ ở commit `16923cd`.

## Trích dẫn

```bibtex
@article{wang2022fast,
  author  = {Wang, Zi-Rui and Du, Jun},
  title   = {Fast writer adaptation with style extractor network for handwritten text recognition},
  journal = {Neural Networks},
  volume  = {147},
  pages   = {42--52},
  year    = {2022},
  doi     = {10.1016/j.neunet.2021.12.002}
}
```

Khi dùng dataset, trích dẫn thêm: Marti & Bunke (IAM, IJDAR 2002), Kleber et al. (CVL, ICDAR 2013), Fischer et al. (WashingtonDB, Pattern Recognition Letters 2012), Liu et al. (CASIA, ICDAR 2011).

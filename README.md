# Lab 03: Fast Writer Adaptation cho nhận dạng chữ viết tay

Đồ án môn Machine Learning: nghiên cứu và tái lập bài báo

> Zi-Rui Wang, Jun Du. *Fast writer adaptation with style extractor network for handwritten text recognition.* Neural Networks 147 (2022), 42–52. <https://doi.org/10.1016/j.neunet.2021.12.002>

Một mạng trích phong cách người viết (**SEN**) được huấn luyện để nhận diện người viết. Đặc trưng phong cách của nó sau đó được đưa vào mạng nhận dạng (CNN + BiLSTM + CTC) dưới dạng bias cho các lớp convolution đầu, để mô hình thích nghi ngay trên từng dòng chữ.

- Đề bài: [`requirement/Lab03.pdf`](requirement/Lab03.pdf)
- Bài báo: [`requirement/`](requirement/)
- Code tham khảo: <https://github.com/Wukong90/Fast-Writer-Adaptation> (submodule, commit `5e868b55`)

## Demo OCR

[Xem cách chạy demo web và cấu hình tiền xử lý](Application/README.md).

## Trạng thái

| Hạng mục | Trạng thái |
|---|---|
| Tái lập trên IAM (tiếng Anh, HETR) | Đã train và benchmark |
| Đánh giá trên tập mới CVL 1.1 | Đã chấm 10.980 ảnh dòng tiếng Anh bằng năm checkpoint IAM v13 |
| Nhánh tiếng Trung (CASIA, HCTR) | Đã viết code, **chưa train và đánh giá trên dữ liệu thật** |

## Kết quả trên IAM

| Ký hiệu | Mô hình |
|---|---|
| M1 | Baseline: CNN + 2 BiLSTM + CTC |
| M2 | M1 + HAM (hybrid attention) |
| M3 | M2 + ghép đặc trưng visual và context |
| M4-global | M3 + SEN, chỉ dùng phong cách toàn cục |
| M4-local | M3 + SEN, thêm phong cách cục bộ (Connection 2, τ=3) |

CER / WER tính bằng %. Cột “Paper” lấy từ Bảng 6 của Wang và Du. Bài báo liệt kê 1.861 dòng trong phần chia test, còn nhóm chấm 1.480 dòng sau lọc (loại 20,5%). Hai giao thức chỉ dùng để đối chiếu tham khảo.

| Mô hình | Validation1 (747 dòng) | Paper | Test (1.480 dòng) | Paper |
|---|---|---|---|---|
| M1 | 5,45 / 20,29 | 5,29 / 19,83 | 6,54 / 22,24 | 6,39 / 22,03 |
| M2 | 4,72 / 18,18 | 4,72 / 18,02 | 5,90 / 20,22 | 5,64 / 20,39 |
| M3 | 4,60 / 17,64 | 4,58 / 17,40 | 5,53 / 18,96 | 5,50 / 19,50 |
| M4-global | 4,42 / 17,00 | — | 5,49 / 18,77 | — |
| M4-local | 4,45 / 16,77 | 4,40 / 16,60 | 5,32 / 18,36 | 5,30 / 18,50 |

Số liệu test lấy từ [bảng IAM đã lưu ở commit `ea8aec3`](https://github.com/NguyenVoTanDuy2006/Intro2ML-Lab3/blob/ea8aec3e700aa046e4197017cdda8e88ac5317d5/output/benchmark/IAM/summary.csv).

Cách đọc kết quả:

- Test lệch Bảng 6 tối đa 0,26 điểm % CER và 0,54 điểm % WER.
- Theo quy tắc chọn bằng validation1 CER, M4-global đứng trước M4-local. Không chọn mô hình dựa trên điểm test.
- M4-local giảm 0,21 điểm CER so với M3. Khoảng bootstrap 95% là [−0,40; −0,03] theo form và [−0,43; +0,01] theo người viết. So sánh dùng các checkpoint đã chọn. Các lượt tinh chỉnh thêm của M4 khiến phép so sánh chưa tách được đóng góp riêng của phong cách.
- Phong cách cục bộ và Connection 2 là phương pháp **trong bài báo** (mục 3.2, Hình 5) mà code IAM của tác giả không có. Đây không phải cải tiến mới của nhóm.

## Cấu trúc thư mục

```text
├── Application/       # Demo OCR, frontend, API và test
├── report/            # Nguồn LaTeX và báo cáo PDF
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
| IAM 3.0 | Huấn luyện và đánh giá HETR | [IAM Handwriting Database](https://zenodo.org/records/19003721) | Nghiên cứu phi thương mại |
| CVL 1.1 | Đánh giá trên ảnh dòng tiếng Anh | [CVL Database](https://cvl.tuwien.ac.at/research/cvl-databases/an-off-line-database-for-writer-retrieval-writer-identification-and-word-spotting/) | CC BY-NC 3.0 |
| WashingtonDB 1.0 | Dữ liệu tham khảo trong bộ sưu tập | <https://fki.tic.heia-fr.ch/databases/washington-database> | Nghiên cứu và giảng dạy phi thương mại |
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

Với tài khoản đã được cấp quyền, mở [bộ trọng số IAM trên Kaggle](https://www.kaggle.com/datasets/nvtd1796/iam-fast-fwa-checkpoints), chọn **version 13**, rồi gắn vào notebook bằng **Add Input**. Để dùng cục bộ, tải và giải nén phiên bản đó vào `output/checkpoints/`:

```text
output/checkpoints/
├── checkpoint_index.json, SHA256SUMS.txt
├── M1/ M2/ M3/ SEN/          # best.pt + metadata
└── M4/global/  M4/local/     # best.pt, last.pt, history.json, run_manifest.json
```

Đối chiếu SHA-256 của các tệp `best.pt` với [manifest benchmark IAM](https://github.com/NguyenVoTanDuy2006/Intro2ML-Lab3/blob/ea8aec3e700aa046e4197017cdda8e88ac5317d5/output/benchmark/IAM/run_manifest.json). Trọng số được lưu riêng trên Kaggle. Repository GitHub hiện ở chế độ riêng tư. Trước khi nộp, nhóm cần kiểm tra quyền ở cả hai nơi bằng tài khoản người chấm hoặc chuẩn bị gói nộp có mã và bản ghi dự đoán. Người chạy suy luận cần thêm quyền truy cập trọng số.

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

> **Tái huấn luyện M4.** Hai checkpoint cuối khởi tạo từ các lượt trước (global ở epoch 119, local ở epoch 19) và có hiệu chỉnh BatchNorm trên ba lớp nhận bias trước validation. `train-fwa.ipynb` trong snapshot `ea8aec3` chưa có bước hiệu chỉnh đã dùng khi tạo các checkpoint cuối. Xem cấu hình tại [manifest M4-global](https://github.com/NguyenVoTanDuy2006/Intro2ML-Lab3/blob/ea8aec3e700aa046e4197017cdda8e88ac5317d5/output/checkpoints/M4/global/run_manifest.json) và [M4-local](https://github.com/NguyenVoTanDuy2006/Intro2ML-Lab3/blob/ea8aec3e700aa046e4197017cdda8e88ac5317d5/output/checkpoints/M4/local/run_manifest.json). Dùng checkpoint v13 để đánh giá lại; huấn luyện từ notebook hiện có có thể cho số khác.

Chi tiết từng notebook: [`notebook/HETR/README.md`](notebook/HETR/README.md).

## Đánh giá trên CVL 1.1

Báo cáo dùng cùng năm checkpoint IAM v13 để chấm **10.980 ảnh dòng tiếng Anh** của 310 người viết từ cả hai split gốc CVL. Kết quả CER/WER trên phiên âm gốc nằm trong [summary_line.csv](https://github.com/NguyenVoTanDuy2006/Intro2ML-Lab3/blob/ea8aec3e700aa046e4197017cdda8e88ac5317d5/output/benchmark/CVL/summary_line.csv). M3 có CER thấp nhất (17,29%) và M4-local có WER thấp nhất (51,49%).

Phiên Kaggle CVL đã ghi đủ dự đoán của năm mô hình trên tập dòng. Trạng thái `incomplete` trong [manifest CVL](https://github.com/NguyenVoTanDuy2006/Intro2ML-Lab3/blob/ea8aec3e700aa046e4197017cdda8e88ac5317d5/output/benchmark/CVL/run_manifest.json) đến từ lỗi kiểm tra số nhóm ở bước tổng hợp cuối. Bảng dòng được tính lại từ dự đoán đã lưu. Snapshot chứa dữ liệu kết quả, manifest và benchmark tổng quát cũ. Hai notebook tiền xử lý và đánh giá CVL đúng với phiên đã chạy chưa được lưu trong snapshot này.

## Tính lại bảng báo cáo từ dự đoán

Dùng Python 3.10 trở lên và tệp `forms.txt` từ gói metadata `ascii.tar` của [IAM](https://zenodo.org/records/19003721). Từ một checkout của repository:

```bash
git fetch origin report train-ocr/sen
review_dir=$(mktemp -d)
git worktree add --detach "$review_dir/report" origin/report
git archive ea8aec3e700aa046e4197017cdda8e88ac5317d5 output | tar -x -C "$review_dir"
python3 "$review_dir/report/report/analysis/make_results.py" \
  "$review_dir/output" --stats-only --iam-forms /duong/dan/IAM/forms.txt
```

Lệnh in CER/WER test, phân rã lỗi, độ nhạy với dấu câu và khoảng bootstrap. Tùy chọn `--iam-forms` thêm khoảng bootstrap IAM theo người viết bên cạnh khoảng theo form. Nhánh `report` chứa script phân tích; commit `ea8aec3` trên `train-ocr/sen` cung cấp các dự đoán đầu vào. Quy trình này chạy trên CPU và chỉ cần quyền đọc các tệp đã lưu.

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

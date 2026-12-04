# Implementation Plan: Tái lập FAST tiếng Anh trên IAM

**Branch**: `train-ocr/sen` | **Date**: 2026-11-22 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/001-iam-english-reproduction/spec.md`

## Summary

Tạo ba notebook Kaggle độc lập: OCR chọn M1/M2/M3, SEN riêng và FWA joint adaptation từ M3 + SEN. Dùng `notebook/train-senocr.ipynb` làm mẫu về cấu trúc notebook và vận hành Kaggle, không lấy cấu hình model/train của notebook đó; cấu hình lấy từ paper, rồi từ code tác giả khi paper không chốt. Lấy topology/model behavior từ `external/Fast-Writer-Adaptation/` tại commit đã audit. Giữ checkout tác giả nguyên trạng. FWA hiện thực style global/local Connection 2 theo paper; code IAM chỉ có global style. Chặn train chính thức đến khi model manifest, strict checkpoint loading và smoke/full-batch preflight đạt.

## Technical Context

**Language/Version**: Python; package metadata yêu cầu Python >=3.12. Ghi Python thực tế của Kaggle notebook vào từng run vì runtime Kaggle do nền tảng quản lý.

**Primary Dependencies**: PyTorch/CUDA có sẵn trong Kaggle image; NumPy, Pillow và scikit-image; tqdm tùy chọn. Notebook lưu scalar history để người dùng tự vẽ biểu đồ sau, không yêu cầu matplotlib khi train. Không cài đè PyTorch CUDA đã cài sẵn. Ghi phiên bản thực dùng.

**Storage**: IAM gắn dưới dạng Kaggle Input hoặc đường dẫn local tường minh; checkpoint/log/config tại `/kaggle/working/weights/<RUN_NAME>/<MODE>/<TASK>/<VARIANT>/`. Không đưa ảnh IAM hoặc checkpoint vào Git.

**Testing**: Không có test suite cục bộ hiện hành. Dùng preflight cấu trúc, smoke forward/backward trên GPU, CTC feasibility, kiểm tra finite loss/gradient và checkpoint save/reload như acceptance gate của spec; không xem smoke là kết quả thực nghiệm.

**Target Platform**: Kaggle Notebook với T4x2 cho SEN (hai GPU, mỗi GPU 16 GB theo tài liệu nền tảng) và GPU 0 cho OCR/FWA. Phải phát hiện GPU thực tế lúc chạy; không mặc định accelerator/quota khả dụng.

**Project Type**: Ba notebook thí nghiệm có thể chạy độc lập; FWA yêu cầu checkpoint OCR M3 và SEN. `src/lab3/` hiện là package khởi đầu, chưa có API huấn luyện cần mở rộng.

**Performance Goals**: Hoàn thành 400 epoch cho mỗi OCR/SEN/FWA run bằng các phiên có thể resume; batch FWA 20 trên một GPU, batch SEN 64 (32/GPU). Thời gian một phiên/epoch và đỉnh VRAM được đo trong preflight; không hứa hoàn thành 400 epoch trong một phiên.

**Constraints**: Bám các thông số paper đã nêu; gắn nhãn rõ lựa chọn code-derived hoặc reproduction-specific. Validation chọn checkpoint; test chỉ chạy sau khóa checkpoint. M1–M3 dùng cùng split, preprocessing, seed và metric. Repo tác giả không sẵn sàng chạy nguyên trạng, do đó không import script train/loader legacy không đổi.

**Scale/Scope**: IAM HETR tiếng Anh; 3 OCR variants, 1 SEN độc lập và 1 joint FWA run từ M3 + SEN. CASIA/HCTR ở feature khác.

## Constitution Check

**Trước Phase 0**: `.specify/memory/constitution.md` còn nguyên placeholder, chưa có nguyên tắc được phê chuẩn để làm gate. Áp dụng hướng dẫn repository trong `AGENTS.md`: giữ adaptation trong phạm vi cần thiết, ghi khác biệt với mã external, không thêm dữ liệu/checkpoint, chọn checkpoint bằng validation và ghi cấu hình/split/metric. Không thấy xung đột với scope đã chốt.

**Sau Phase 1**: Pass có điều kiện theo `AGENTS.md`: deliverable đặt ở notebook vì đây là môi trường chạy đích; mã tác giả chỉ làm nguồn tham chiếu; không sửa external checkout; cấu hình/nguồn/sai khác được ghi; không tạo bộ test mới theo plan. Bắt buộc hoàn thành smoke gate trước train dài. Không có vi phạm hiến chương cần ngoại lệ.

## Project Structure

### Documentation (this feature)

```text
specs/001-iam-english-reproduction/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/
│   └── notebook-run-config.md
└── tasks.md                 # tạo ở Phase 2 bằng $speckit-tasks
```

### Source Code / Experiment Deliverables

```text
notebook/
├── train-ocr.ipynb          # M1/M2/M3; thay cấu hình variant trong một cell
├── train-sen.ipynb          # SEN độc lập
└── train-fwa.ipynb          # joint CTC adaptation: M3 + SEN encoder + Bridge

external/Fast-Writer-Adaptation/  # chỉ đọc; mã tác giả và dữ liệu tham chiếu
src/lab3/                         # entry point hiện tại không đổi trong feature này
```

**Structure Decision**: Dùng notebook tự chứa để phù hợp Kaggle và chuyển đổi pattern IAM/data/checkpoint từ notebook hiện có mà không yêu cầu Kaggle clone repo hoặc cài package từ mạng. `train-senocr.ipynb` chỉ là mẫu cấu trúc; cấu hình FWA được lấy từ paper, rồi từ `train_FWA.py` nếu paper không nêu. FWA yêu cầu M3 + SEN checkpoint train-mode và kiểm tra chung IAM fingerprint/writer map. Notebook FWA dùng paper Connection 2 global/local style; τ=3, boundary replicate, nội suy theo width và các kích thước chưa nêu là reproduction choices. Batch 20 lấy từ paper's “similar strategy” cho IAM; source FWA đặt 16, được ghi thành discrepancy. Optimizer cập nhật recognizer/SEN encoder/Bridge; classifier writer ID không tham gia nhánh adaptation. Không sửa checkout tác giả và không đưa training package vào `src/lab3/`.

## Implementation Design

1. Giữ `external/Fast-Writer-Adaptation/` read-only; ghi commit nguồn và nguồn từng module trong metadata/log. Tái sử dụng topology OCR IAM, alphabet, loader split, preprocessing, transform candidates và công thức decode/metric sau khi chỉnh theo spec.
2. OCR model dùng một trunk chung với cờ kiến trúc rõ ràng: `use_ham` và `use_visual_context`. M1 tắt cả hai; M2 bật HAM; M3 bật cả HAM và nối visual/context. Tắt HAM phải bỏ cả SEB và SimAM/PFM theo source, không bỏ residual CNN/BiLSTM. Tắt fusion dùng feature context 512 chiều; M3 dùng concatenation 1024 chiều. Classifier theo đó là `512→81` hoặc `1024→81`.
3. SEN model giữ bốn conv block, channels `1→16→32→64→128`, pooling/mapping đã khóa trong spec, một BiLSTM hidden 128 hai chiều, global mean pooling và classifier 283 lớp. Đặt `batch_norm=False`; không augmentation cho SEN.
4. Giữ OCR global batch 20 trên một GPU mặc định; SEN global batch 64, `DataParallel` trên hai T4, batch đầy đủ chia 32/32. Xác nhận GPU ID/name, batch được chia như dự kiến và peak allocated VRAM bằng batch thật. Nếu không fit, dừng và báo sai khác; không âm thầm đổi batch của reproduction run.
5. Dùng atomic best/last checkpoint và resume qua các epoch; không lưu partial batch. Dừng giữa các epoch khi gần hết session budget. Bỏ gradient clipping 5.0 hiện có trong notebook vì không thấy ở script huấn luyện tác giả; giữ FP32, không AMP, không scheduler và không đổi LR trong run. Mỗi checkpoint gắn run contract/config fingerprint để ngăn resume nhầm stage, model variant, split hoặc batch. Tách validation khỏi train; khóa OCR bằng CER/WER trên validation1, SEN bằng top-1 accuracy trên writer holdout.
6. Ghi epoch/loss/metric/thời gian/VRAM, dataset counts, seed, model manifest, runtime/package versions, GPU topology, checkpoint và nguồn. Dùng các cổng kiểm tra trước 400 epoch theo FR-015; test chỉ được chạy sau khi chọn checkpoint xong.
7. FWA nạp strict train-mode checkpoint M3 và SEN, xác minh dataset fingerprint, writer map, image/alphabet contract và ghi SHA-256. Dùng global/local Connection 2 theo paper; τ, boundary, width interpolation và phần dimension không được IAM paper/code chốt đều được ghi là reproduction choices. Trainable path gồm recognizer, SEN encoder và Bridge; SEN classifier không nhận CTC gradient. Batch 20 là paper-first theo “similar strategy” ở IAM §4.3, còn source IAM dùng 16 và được ghi thành discrepancy.

## Complexity Tracking

Không có vi phạm constitution hoặc yêu cầu tạo thêm project/module layer. Ba notebook độc lập giữ OCR, SEN và FWA checkpoint contracts tách biệt; FWA chỉ bắt đầu khi có M3 và SEN đã chọn.

# Implementation Plan: Notebook huấn luyện FAST tiếng Trung

- **Branch:** `train-ocr/sen-hctr`
- **Date:** 2026-11-25
- **Feature spec:** [FAST Chinese Reproduction v1.2](../../docs/chinese/FAST_Chinese_Reproduction_spec.md) ([đầu vào Spec Kit](spec.md))
- **Tham chiếu notebook:** [SEN tiếng Anh](../../notebook/train-sen.ipynb), [hướng dẫn Kaggle](../../notebook/README.md) và [audit HCTR](../../docs/chinese/CHINESE_TRAINING_AUDIT.md).

## Summary

Tạo sáu notebook chính và một notebook đối chứng. Các notebook gọi chung module `lab3.chinese` và đọc cấu hình theo run. Phân loại phạm vi bằng **Core**, **Ablation**, **Optional**. Các tag nguồn P1–P10/D/R/U giữ nguyên như spec.

Bàn giao Kaggle gồm **một Dataset riêng tư `nvtd1796/fast-chinese-source`** chứa notebook, source Python và config cùng phiên bản. Dùng profile CLI `nvtd`; Kaggle API đã xác nhận username/owner slug tương ứng là `nvtd1796`. Đóng gói và push sau khi code đã được triển khai và vượt qua kiểm tra gói. Dataset CASIA và artifact train được gắn riêng.

Bàn giao đầu tiên là pilot có dữ liệu CASIA thật cho M0, M1, forced alignment và decoder trên cùng phân hoạch dev. Sau đó nối baseline M2 và SEN M3, rồi train FAST Connection 2, `tau=3`. Dùng duy nhất một notebook FAST cho ma trận. Review đã cho phép lập kế hoạch, implement, test và pilot. Tiến trình full train và mở kết quả ICDAR cuối phụ thuộc vào kết quả pilot và quyết định chạy đầy đủ.

## Technical Context

| Hạng mục | Quyết định |
|---|---|
| Python và dependencies | Viết toàn bộ pipeline HCTR bằng Python ≥3.12 theo `pyproject.toml`, gồm parser, GMM–HMM/PHMM, decoder, các model và vòng train. Dùng NumPy/SciPy cho tính toán HMM và state tying theo khối, Pillow cho ảnh, PyTorch cho các model neural. Dự kiến extra `chinese-notebooks` và lockfile cho local. Trên Kaggle kiểm tra và ghi phiên bản PyTorch/CUDA đã có cùng package revision. |
| Runtime | Linux local cho test và pilot CPU được giới hạn. Kaggle hoặc Colab có GPU phù hợp cho preflight neural và pilot. Chọn GPU theo kết quả kiểm tra thay vì đòi hai T4 như notebook IAM. |
| Dữ liệu | ZIP hoặc file GNT/DGRL đã giải nén trong nguồn chỉ đọc. Index thành viên ZIP và record offset. Tách manifest theo stage. Dùng shard hoặc memmap cho feature/nhãn, cache có giới hạn. |
| Kiểm thử | `unittest` dưới `tests/` cho parser, toán HMM/decoder, custom GRU, masking, config, frozen backbone, resume và smoke end-to-end. Chạy dữ liệu thật ở pilot để đo tài nguyên. |
| Quy mô | Full target 7.360 lớp, 36.800 state M0, 22.080 state M1, 1.836 writer ID SEN. Subset xây vocab/state map riêng, dùng kích thước suy từ artifact. |
| Ngân sách | Ghi wall time, RSS, VRAM, intermediate disk, throughput và checkpoint reserve. Preflight nhận budget khai báo theo môi trường. Pilot cân số dòng theo độ dài và số writer, rồi đo thay vì cam kết runtime. |

## Constitution Check

**Trước Phase 0.** Constitution trong `.specify/memory/constitution.md` hiện là template chưa ratify. Gate thực tế lấy từ [AGENTS.md](../../AGENTS.md), spec v1.2 và review. Mọi module dự án nằm dưới `src/lab3/`. Giữ raw archives và code tham chiếu tác giả làm input. Ghi split, seed, checkpoint, công thức CER và nguồn tham số.

**Sau Phase 1.** Thiết kế đạt ở mức kế hoạch. Tách input/dev/ICDAR và output theo stage, mode, fingerprint. Các test được ghi trong quickstart. Ngưỡng tài nguyên, occupancy và kết quả alignment là gate thực thi trên pilot. CER dev của subset được báo theo vocabulary của subset.

## Project Structure

### Tài liệu feature

```text
specs/002-fast-chinese-notebooks/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
└── contracts/notebook-run.md
```

### Cấu trúc đề xuất cho phần implement

```text
notebook/chinese/
├── 01_prepare_casia.ipynb
├── 02_train_hmm_phmm.ipynb
├── 03_train_cnn_phmm.ipynb
├── 04_train_sen.ipynb
├── 05_train_fast.ipynb
├── 06_evaluate_chinese.ipynb
└── 07_train_writer_code.ipynb         # Optional
configs/chinese/
├── smoke.toml
├── preflight.toml
├── pilot.toml
└── full.toml
src/lab3/chinese/
├── data/                            # archive, parser, writer map, manifest, frame reader
├── hmm/                             # graph, emissions, EM, tying, alignment, decoder
├── models/                          # CNN recognizer, SEN, FAST fusion & adapters, WCNN
├── training/                        # samplers, schedulers, checkpoints, stage runners
└── evaluation/                      # CER, reports, prediction validation
tests/chinese/                       # test_*.py
```

`data/` hiện chứa các archive local. Mỗi notebook nhập package Python và đọc config từ cùng bundle Kaggle qua `source_root`. Dataset CASIA, checkpoint và artifact từ các bước trước được gắn theo nhu cầu từng notebook. Xem [contract](contracts/notebook-run.md).

### Đóng gói và phát hành trên Kaggle

```text
dist/kaggle/fast-chinese-source/
├── dataset-metadata.json               # id: nvtd1796/fast-chinese-source
├── README.md                           # hướng dẫn và điều khoản source-only
├── bundle-manifest.json               # release state, revision, ZIP SHA-256, file hashes
└── fast-chinese-source.zip
    ├── notebook/chinese/               # các .ipynb đã implement và kiểm tra
    ├── src/lab3/
    ├── configs/chinese/
    ├── pyproject.toml
    ├── uv.lock
    ├── README.md                       # hướng dẫn ở archive root
    └── bundle-manifest.json            # revision và SHA-256 cho từng file
```

1. Implement notebook, source và config. Dùng script đóng gói bằng Python và danh sách file cho phép để viết ZIP. Bao gồm các notebook thuộc phạm vi bàn giao đã sẵn sàng, ghi rõ M7 nếu chưa triển khai. Loại output của các cell, raw CASIA, artifact train, checkpoint, môi trường local và credentials khỏi gói.
2. Giải nén ZIP vào thư mục tạm để kiểm tra layout/hash và chạy smoke từ bản giải nén. Kiểm tra import package, load config và khởi động notebook bằng đường dẫn bên ngoài repo. Chỉ push gói đã qua kiểm tra.
3. Push bằng tài khoản `nvtd`. Tạo Dataset bằng `kaggle datasets create` lần đầu, dùng `kaggle datasets version` cho bản cập nhật. Ghi dataset ID, version, revision và SHA-256. Dùng cùng version cho các run trong ma trận. [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md)
4. Trên Kaggle, nhập file `.ipynb` cần chạy vào một Kaggle Notebook và dùng **Add Input** để gắn version của Dataset đó. Kaggle có thể bung source ZIP vào thư mục con `fast-chinese-source/`; bootstrap dò nested layout hoặc bung file ZIP vào `/kaggle/working`. Xác nhận import, config và smoke trên đúng version đã phát hành. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)

## Notebook layout và các điểm kế thừa từ SEN IAM

Mỗi notebook dùng bố cục: mục tiêu và prerequisite → **một cell cấu hình** → runtime/artifact check → audit manifest → sơ đồ model và shape → dispatch → kết quả, history, checkpoint và resume. Mặc định `smoke`. `preflight` kiểm tra thật một lát cắt hoặc logical batch chuẩn. `pilot` có ngân sách và split dev rõ ràng. `train` là run full được khoá mặc định. Giữ đường dẫn Kaggle, manifest fingerprint, `last.pt`, `best.pt` khi có tiêu chí dev, `history.json` và lưu nguyên tử theo [notebook tham chiếu](../../notebook/train-sen.ipynb). Cell gọi code trong package, còn topology HCTR được định nghĩa từ spec.

| Notebook | Cấu hình, xử lý và đầu ra |
|---|---|
| **01 · Prepare CASIA** | Chọn root và profile, audit archive/split, parse GNT/DGRL, chuẩn hoá nhãn, dựng vocab/writer map, xem overlay tâm frame; xuất manifest versioned cho M0/M1, M2, M3, FAST, dev. Có thể thống kê frame count từ frame plan SEN mà không materialize ảnh. |
| **02 · Train HMM/PHMM** | Stage switch `m0 / m1 / align / dev_decode`. Fit PCA từ train. Lưu M0 sau mỗi vòng EM, M1 sau từng cây/pha, và alignment shard riêng. Đo CER M0/M1 trên cùng dev, ghi occupancy, ảnh minh họa bốn lớp garbage và tài nguyên. |
| **03 · Train CNN–PHMM** | Nạp frame labels của M1 và kiểm tra map/hash. Chạy forward, CE và decode trên dev. Train M2 từ đầu; khoá checkpoint epoch 3 cho giao thức final. Giữ fixed alignment mặc định. |
| **04 · Train SEN** | Nạp manifest writer ID và holdout từ 01. Length bucketing và mask. Báo dev IDL, top-1, số frame, số ảnh, optimizer steps và LR. Lưu `best.pt` theo dev IDL và lưu encoder cùng metadata. Chạy song song với 02–03 được. |
| **05 · Train FAST** | Nạp M2/M3 và alignment. Chọn `fusion_strategy`, `tau`, `local_context`, `target_epochs` và resume. Mỗi job chạy một cấu hình. E13 lưu epoch 1, E14 resume đúng checkpoint/optimizer E13 để lưu epoch 2. E02–E12 dùng lại notebook và hai checkpoint gốc. |
| **06 · Evaluate Chinese** | Chọn bộ checkpoint đã khoá. Decoder chung và corpus CER trên dev hoặc bài đánh giá được cho phép. Xuất predictions, bảng CER, split/checkpoint hashes, số lỗi và đường cong. Có thể vẽ t-SNE Fig. 7–8 từ embeddings đã lưu. |
| **07 · Train Writer Code** | Optional. Dùng M2/M1, train và lưu WCNN. Tạo pseudo-state từ lượt giải mã đầu và fit writer code trên support. Xuất bảng support/query riêng có cùng query IDs cho M2/FAST/M7. |

## Kiến trúc model và cấu hình train

### M0/M1 · Nhận dạng thống kê, nhãn frame và decoder

- **M0.** `[T,50]` (gradient 256D → PCA 50D). HMM lexical trái sang phải 5 state/lớp, cộng bốn lớp `line_start`, `line_end`, `short_gap`, `unknown`, tổng 36.800 untied state. Dùng topology và khởi tạo garbage ở spec §5.1.1. Embedded Baum–Welch trên đồ thị train bị ràng buộc bởi transcript, covariance diagonal, 1→40 Gaussian/state theo occupancy. 40 vòng là ngân sách khởi đầu. Giữ số mixture hiệu dụng và kiểm tra hội tụ sau lịch tăng mixture.
- **M1.** Ước lượng likelihood từ occupancy, moment bậc một và moment bậc hai đầy đủ `50×50` của lexical state. Tạo câu hỏi với K-means trọng số occupancy (R), split theo likelihood gain và merge chính xác theo mức giảm likelihood trên từng vị trí trong 5 cây. Mỗi cây split tối đa 4.854 lá và merge về 4.412, giữ riêng 20 state garbage. Tổng 22.080 emission ID. Khởi tạo từ stats pooled, train lại GMM trên đồ thị tied, forced align bằng Viterbi cho từng frame train.
- **Decoder chung.** Log-density GMM cho M0/M1 và `log_softmax − log(state_prior)` cho M2/FAST/M7. Cộng log transition của HMM và decode đồ thị tự do, giữ path gắn với ký tự. Dùng đồ thị có transcript cho forced alignment train. Module đọc skeleton spec §9, giữ ký hiệu unknown nội bộ và quy tắc CER trong [contract](contracts/notebook-run.md).

### M2 · CNN–PHMM baseline

Input `[B_frames,1,48,48]`. Tất cả Conv theo thứ tự Conv → BN → ReLU và stride 1. Conv1–13 kernel 3×3, padding 0 ở Conv1 và 1 ở Conv2–13. Conv14 kernel 1×1, padding 0. Bốn MaxPool 3×3 stride 2, padding 0.

```text
Conv1(100) → Pool
 → Conv2–5(100, 200, 300, 300) → Pool
 → Conv6–9(300, 400, 500, 500) → Pool
 → Conv10–13(500, 600, 700, 700) → Pool
 → Conv14(700, 1×1) → Flatten(700) → FC(500) + ReLU → FC(K)
```

Không gian sau mỗi pool là 22×22, 10×10, 4×4, 1×1. `K=22.080` ở full hoặc lấy từ state map ở pilot. Dùng mean state CE trên frame hợp lệ. SGD LR 0,01, momentum 0,9, weight decay 0,0001, effective batch 1.000 frame, LR ×0,92 mỗi 4.000 optimizer step, 3 epoch. Giữ BN epsilon `1e-5` (R) và ghi physical batch/BN khi tích luỹ gradient.

### M3 · SEN độc lập

Input `[B_images,T,1,48,48]` với độ dài thật. Conv → BN → ReLU: `1→50→100→150→200→250`. MaxPool cùng cấu hình M2 sau mỗi Conv trong bốn Conv đầu. Kernel/padding lần lượt `3×3/0`, ba lớp `3×3/1`, cuối `1×1/0`. Flatten thành 250D/frame. GRU một chiều 200D dùng Eqs. 10–13, với reset nhân vào hidden *trước* phép chiếu recurrent của candidate. Trả local `[B,T,200]`, global masked mean `[B,200]`, logits writer qua FC `200→1.836` ở full. Tách frame hợp lệ trước CNN/BN và bỏ padding khỏi recurrence, mean, IDL và scheduler.

SGD LR 0,1, momentum 0,9, weight decay 0,0001, effective batch 64 ảnh, gradient clip 5, tối đa 50 epoch. Chọn min dev IDL, early stopping patience 5 và min_delta 0,0001. LR ×0,92 mỗi 4 triệu đơn vị, mặc định valid frame thực; đối chiếu trajectory theo ảnh trên dev như [research.md](research.md).

### M4–M6 · FAST dùng chung model và notebook

Giữ trọng số và BN của M2, bỏ head writer của M3. Từ cùng dòng ảnh, SEN tạo `g ∈ R^200` và `l_t ∈ R^d`. Mặc định lấy toàn cửa sổ với `d=200(2tau+1)`, replicate theo độ dài thật. Ablation dùng `tau=0,1,2,3`.

| Variant | Fusion |
|---|---|
| M4 · `without_global` | `local: d → 200 → 200`. |
| M5 · `connection_1` | `concat(global, local): (200+d) → 200 → 200`. |
| M6 · `connection_2` | `global: 200 → 200 → 100`, `local: d → 200 → 100`, concat → 200. |

Mỗi tầng fusion Linear có ReLU. Năm adapter Linear `200→[100,100,200,300,300]` thêm bias theo kênh vào Conv1–5 trước BN/ReLU (R). Adapter identity, weight std 0,001 và bias 0 khi khởi tạo. Train SEN encoder, fusion và adapter bằng state CE, batch một dòng, SGD LR 0,001, momentum 0,9, weight decay 0,5, clip 5, không LR scheduler. E13 epoch 1 và E14 epoch 2 cùng run. 12 cấu hình chính dùng cùng pretrained hashes, seed và protocol. `three_point` là thử nghiệm pilot có ID riêng.

### M7 · WCNN–PHMM tùy chọn

Khởi tạo từ M2. Một code 200D cho mỗi writer trong train, năm ma trận không intercept `A_p V_r` cho Conv1–5 trước BN/ReLU, backbone cố định. SGD trên state CE sum theo một dòng. LR 0,001 ×0,8 mỗi 5 triệu frame. Mỗi writer mới có code riêng, fit trên pseudo-state từ lượt decode đầu, LR 0,001 và cập nhật code một lần mỗi dòng support (R). Áp dụng support/query của §10 spec với bảng kết quả riêng.

## Phase 0 và Phase 1: trình tự bàn giao

1. **Phase 0 (kế hoạch)** — [research.md](research.md) ghi quyết định runtime, chính xác/chi phí của state tying, scheduler SEN, context FAST, realignment, decoder và ranh giới đánh giá.
2. **Phase 1 (thiết kế)** — [data-model.md](data-model.md) xác định artifact và split; [notebook-run.md](contracts/notebook-run.md) định nghĩa interface; [quickstart.md](quickstart.md) định nghĩa kiểm thử và pilot.
3. **Thứ tự implement sau khi tách tasks** — 01 → 02 → 03; 01 → 04 độc lập; (03 + 04) → 05 → 06. Làm E13/E14 trước khi mở rộng ma trận. 07 sau khi baseline, decoder và query contract ổn định.
4. **Bàn giao Kaggle** — kiểm tra bundle, push một Dataset riêng tư, gắn version đã phát hành và chạy smoke. Việc phát hành code có thể hoàn tất ở mức pilot.
5. **Gate trước mọi full run** — review report trên dữ liệu thật theo quickstart, khoá decoder/config bằng dev, xác minh thực tế về RAM, đĩa, VRAM và thời gian. 9,17% và 8,51% là mốc tham chiếu của paper trên bộ đầy đủ.

## Complexity Tracking

Năm cây PHMM, phiên bản artifact và notebook riêng theo stage xuất phát từ cấu trúc bài toán và nhu cầu resume trên Kaggle. M0/M1 dùng chung notebook, M4–M6 dùng chung model/trainer. Không có ngoại lệ với quy tắc repo cần phê duyệt thêm ở mức thiết kế.

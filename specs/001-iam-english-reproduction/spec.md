# Feature Specification: Tái lập FAST tiếng Anh trên IAM

**Feature Branch**: `[train-ocr/sen]`

**Created**: 2026-11-22

**Status**: Implementation in progress — notebook OCR, SEN và FWA đã được viết; Kaggle preflight/full training còn chờ chạy

**Input**: Yêu cầu ban đầu là tái lập M1/M2/M3 và SEN riêng; phạm vi được mở rộng sau khi có các checkpoint OCR để thêm notebook joint FWA từ M3 + SEN, ưu tiên cấu hình paper rồi dùng code khi paper không nêu.

## User Scenarios & Testing *(mandatory)*

### User Story 1 — So sánh ba recognizer OCR (Priority: P1)

Người nghiên cứu huấn luyện M1, M2 và M3 trên cùng giao thức IAM để đo riêng ảnh hưởng của HAM và Visual/Context Fusion.

**Why this priority**: Đây là ba cấu hình OCR người dùng nêu và là ba hàng đầu trong Bảng 6 của bài báo.

**Independent Test**: Kiểm tra manifest kiến trúc và smoke test từng biến thể, train trên cùng split, chọn checkpoint bằng quy tắc validation1 đã chốt, rồi tính CER/WER bằng cùng bộ đánh giá.

**Acceptance Scenarios**:

1. **Given** IAM và split đã được audit, **When** người dùng chọn M1, M2 hoặc M3, **Then** model summary xác nhận cùng CNN/BiLSTM trunk, đúng cờ HAM/fusion và kích thước classifier được quy định trước khi bắt đầu epoch train.
2. **Given** smoke forward/backward của cả ba biến thể đã qua, **When** train đủ 400 epoch, **Then** checkpoint được chọn bằng validation1 CER thấp nhất, WER là tiêu chí phụ khi CER bằng nhau, và test chỉ chạy sau khi checkpoint đã khóa.

### User Story 2 — Huấn luyện SEN độc lập (Priority: P1)

Người nghiên cứu huấn luyện SEN trên IAM để phân loại writer ID và lưu checkpoint có thể dùng cho giai đoạn adaptation sau này.

**Why this priority**: Bài báo huấn luyện SEN riêng bằng IDL trước giai đoạn kết hợp; người dùng yêu cầu thêm quy trình/notebook riêng cho SEN.

**Independent Test**: Huấn luyện SEN với batch tổng 64 trên hai GPU T4, chọn checkpoint có top-1 accuracy cao nhất trên holdout IAM train, rồi xác nhận output có 283 writer classes.

**Acceptance Scenarios**:

1. **Given** split SEN train/holdout sau audit, **When** chạy một batch trên hai GPU, **Then** batch tổng 64 được chia thành 32 mẫu mỗi GPU ở batch đầy đủ, logits có shape `[B, 283]`, và model không dùng BatchNorm.
2. **Given** các checkpoint theo epoch, **When** chọn checkpoint SEN, **Then** lấy top-1 writer accuracy cao nhất trên holdout (quy tắc triển khai; paper chỉ nói chọn theo kết quả verification), không dùng IAM test hoặc validation1.

### User Story 3 — Joint adaptation FWA từ M3 và SEN (Priority: P1)

Người nghiên cứu nạp checkpoint M3 tốt nhất và checkpoint SEN đã huấn luyện riêng, rồi fine-tune hệ thống joint bằng CTC trên IAM train. Notebook dùng global/local style theo paper, lưu checkpoint/resume riêng cho FWA, chọn trên validation1 và chỉ đánh giá test sau khi khóa checkpoint.

**Why this priority**: Đây là hàng `+HAM +Vis +SEN` của Table 6 và là bước tiếp theo sau khi đã có các checkpoint OCR cùng SEN.

**Independent Test**: Nạp strict hai checkpoint đúng contract; kiểm tra state-dict/manifest, logits `[222,B,81]`, ba adapter bias tại convolution sớm, style tensor, CTC loss/gradient hữu hạn và save/reload trên smoke hoặc full-batch preflight.

**Acceptance Scenarios**:

1. **Given** M3 và SEN checkpoint ở chế độ `train` cùng IAM fingerprint, **When** FWA khởi tạo, **Then** cả hai state-dict được nạp strict và nguồn checkpoint/hash được ghi; M1/M2 không được dùng làm input FWA.
2. **Given** preflight đạt, **When** FWA train, **Then** joint CTC cập nhật M3 recognizer, SEN encoder và Bridge, không cập nhật writer classifier không tham gia nhánh style; resume giữ nguyên run contract.
3. **Given** các epoch hoàn tất, **When** chọn checkpoint, **Then** dùng validation1 CER thấp nhất, WER phá hòa, epoch sớm hơn nếu còn hòa; test chỉ chạy sau khi đạt 400 epoch và khóa checkpoint.

### Scope Boundary — Giai đoạn hiện tại

Giai đoạn này bao gồm M1, M2, M3, SEN độc lập và notebook FWA khởi tạo từ M3 + SEN. Đây là quy trình joint training hướng tới hàng `+HAM +Vis +SEN` của Table 6; kết quả paper chỉ là mốc đối chiếu, chưa thể tuyên bố tái lập cho đến khi Kaggle training/evaluation hoàn tất. CASIA tiếng Trung nằm ngoài feature này.

### Edge Cases

- Bảng 3 của bài báo nêu số lượng split trước lọc: IAM train 6.161 dòng, validation1 900, validation2 940, test 1.861. Loader của repo tác giả bỏ trạng thái `err`; audit repo đếm được sau lọc `ok`: 5.419, 747, 792 và 1.480 dòng. Kết quả phải ghi cả số thô và số mẫu thực sự được dùng.
- SEN dùng holdout 500 dòng tách từ train trước lọc trạng thái; repo audit còn 4.970 dòng train và 449 dòng holdout sau lọc `ok`. Audit pipeline hiện tại loại thêm một mẫu `ok` của writer không còn mẫu `ok` trong train, nên có 448 mẫu SEN validation thực dùng; xác nhận lại con số từ split thực tế khi nạp dữ liệu.
- IAM validation/test có writer khác tập train; vì vậy không dùng các tập đó để chọn SEN phân loại writer ID.
- Bài báo không công bố seed, GPU, scheduler, hidden dimensions OCR hay nhiều chi tiết preprocessing. Các lựa chọn bổ sung phải được ghi là lựa chọn của lần tái lập, không gọi là thông số bài báo.
- Bài báo gọi phép augmentation thứ hai là “cut”, còn repo dùng shear. Phạm vi hiện tại dùng shear với đúng danh sách paper; không thêm `RandomAffine`. Đơn vị, thứ tự, xác suất và fill lấy theo cách gọi transform trong repo, không coi là thông số paper.
- Các số Bảng 6 là mốc đối chiếu, không phải điều kiện bắt buộc phải khớp tuyệt đối khi khác seed, phần cứng hoặc chi tiết triển khai.
- FWA cần checkpoint M3 và SEN; bộ ba checkpoint M1/M2/M3 không thay thế checkpoint SEN. Notebook dừng rõ ràng nếu thiếu SEN hoặc fingerprint/writer map không khớp.
- FWA script IAM dùng batch 16, trong khi paper nói joint stage dùng chiến lược giống recognition network. Notebook ưu tiên batch 20 từ paper; batch 16 được ghi là khác biệt code-derived.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Phạm vi dữ liệu hiện tại MUST giới hạn ở HETR tiếng Anh trên IAM, không bao gồm thí nghiệm CASIA tiếng Trung.
- **FR-002**: Quy trình MUST giữ nguyên split IAM theo bài báo: train, validation1, validation2 và test. Validation1 dùng chọn checkpoint OCR; test chỉ dùng báo cáo cuối, không dùng điều chỉnh tham số. Vì paper và script chỉ nêu “best model” mà không chốt metric chọn, quy tắc của dự án là validation CER thấp nhất, WER làm tie-break; nếu cả hai bằng nhau thì chọn epoch sớm hơn.
- **FR-003**: M1 MUST là baseline CRNN + CTC, không có HAM, không có visual/context fusion.
- **FR-004**: M2 MUST giữ nguyên CNN/BiLSTM trunk của M1, bật đầy đủ HAM (channel SEB và parameter-free spatial module), không có visual/context fusion.
- **FR-005**: M3 MUST giữ CNN/BiLSTM trunk và HAM của M2, rồi nối visual feature và context feature trước classifier. Kích thước classifier của M3 được phép khác M1/M2 theo chiều nối feature.
- **FR-006**: M1–M3 MUST dùng ảnh 124 × 1751, global batch 20, RMSProp learning rate cố định 0,0005 và 400 epoch. RMSProp, batch, LR và epoch khớp HETR paper; learning rate cố định và `CTC reduction=sum` là code-derived từ script tác giả. Không chia tổng CTC loss cho batch. OCR hidden sizes và tham số paper không nêu phải được ghi riêng.
- **FR-007**: Ảnh train OCR MUST áp dụng rotation candidates `[-0.5, -0.3, -0.1, 0.1, 0.3, 0.5]` độ và shear candidates `[-0.5, -0.3, -0.1, 0.3, 0.5]` radian; danh sách shear lấy đúng paper, nên không thêm mức `+0.1` mà có trong code. “Cut” được diễn giải thành shear theo lựa chọn đã xác nhận. Theo gate lồng nhau của source, xác suất biên mỗi phép là 0,25; nếu cả hai được chọn thì rotation xảy ra trước shear. Transform dùng constant border 0 và interpolation bậc 1. Không áp dụng `RandomAffine`. SEN, validation và test không augmentation. Xác suất, đơn vị và fill là diễn giải code-derived, không phải thông số paper.
- **FR-008**: Mỗi run MUST lưu model manifest, seed, split, số mẫu raw/usable, preprocessing/augmentation parameters và library versions, batch global/per-GPU, parallelization method, GPU IDs, checkpoint epoch, validation metric, test CER/WER và checkpoint nguồn. Vì paper không công bố seed, dùng seed 42 chung cho M1–M3, SEN và FWA, rồi ghi rõ đây là seed của lần tái lập.
- **FR-009**: OCR MUST dùng đúng alphabet/order của IAM loader tác giả, ký hiệu `_` ở index 0 làm CTC blank, input length bằng số timestep đầu ra và target length bằng transcript length. Từ chối transcript có ký tự ngoài alphabet thay vì bỏ âm thầm. Greedy CTC MUST lấy argmax theo timestep, collapse ký tự lặp liên tiếp rồi xóa blank; không dùng language model hoặc lexicon. CER là Levenshtein trên ký tự; WER là Levenshtein trên token tách bởi một dấu cách; giữ nguyên hoa/thường và dấu câu, chỉ đổi `|` thành khoảng trắng như loader; cộng tổng lỗi chia tổng ký tự/từ tham chiếu.
- **FR-010**: SEN MUST bám phần IAM paper: đúng bốn convolution blocks, một BiLSTM và writer classifier; dùng IDL, global batch 64, RMSProp initial learning rate 0,0005, 400 epoch. Theo lựa chọn phần cứng đã có, batch đầy đủ được chia trên hai T4 với 32 mẫu mỗi GPU; run record ghi rõ phương pháp data-parallel thực tế.
- **FR-011**: SEN MUST chọn checkpoint theo top-1 writer accuracy cao nhất trên holdout train (quy tắc triển khai vì paper không nêu metric selection cụ thể); chỉ giữ holdout mẫu của writer còn ít nhất một train sample `ok`. Trong snapshot audit này, 500 holdout thành 449 dòng `ok`, rồi còn 448 sau khi loại writer không có mẫu train usable. Không dùng IAM test hoặc validation1 để chọn SEN.
- **FR-012**: Deliverables MUST gồm một notebook OCR có thể chọn M1/M2/M3, một notebook SEN riêng và một notebook FWA riêng.
- **FR-013**: Notebook FWA MUST khởi tạo từ checkpoint train-mode M3 (`task=ocr`, `variant=M3`, HAM/fusion bật) và checkpoint train-mode SEN. Cả hai checkpoint phải khớp ảnh, IAM dataset fingerprint và SEN writer map đã audit; M1/M2 không phải FWA input.
- **FR-014**: Dòng IAM có trạng thái khác `ok` MUST bị loại khỏi train/validation/test theo loader tác giả; báo cáo số raw, số sau `ok` filtering và số bị loại thêm vì writer không có train sample usable.
- **FR-015**: Trước khi chạy đủ epoch, từng M1/M2/M3/SEN/FWA MUST có model manifest kiểm tra lớp, channel, kernel, stride, padding, pooling, attention/style placement và feature/classifier/adapter shapes; smoke forward/backward MUST xác nhận OCR/FWA logits `[222,B,81]`, SEN logits `[B,283]`, CTC feasibility, finite loss/gradients và checkpoint load/save behavior.
- **FR-016**: Preprocessing MUST đọc grayscale, đảo và scale pixel thành float32 `[0,1]`; augmentation OCR diễn ra trước resize/padding; giữ aspect ratio, thu nhỏ ảnh vượt kích thước, pad giữa canvas 124 × 1751 bằng giá trị 1; không crop, center, deslant hay enhance contrast. Mỗi tensor MUST có shape `[1,124,1751]`.
- **FR-017**: SEN MUST dùng đúng bốn conv 3×3, stride 1, padding 1 với channels `1→16→32→64→128`, ReLU và không tạo BatchNorm module theo lựa chọn adaptation của dự án. Đây không phải behavior hiện tại của `WIDNN`: mã upstream truyền `batch_norm=True` cho các ConvBlock. Ghi rõ khác biệt này trong manifest. Pooling code-derived được cố định lần lượt là `3×3/2`, `2×2/2`, `2×2/2`, `(2,1)/(2,1)`; map-to-sequence `128→32`, một BiLSTM hidden size 128 hai chiều, mean pooling và classifier 256→283. Các kernel/pooling/hidden sizes này là chi tiết code-derived vì IAM paper không công bố đầy đủ.
- **FR-018**: OCR architecture MUST dùng cùng trunk code-derived của `HAMVisContexNN`: stem conv `1→32, 3×3`; block 1 `32→32→32`; block 2 `32→64→64`; block 3 bắt đầu `64→128` và có tổng bốn conv 128 kênh; block 4 `128→256→256→512→512` với kernel cuối `3×1` và `2×1`; mọi conv stride 1, batch normalization trước ReLU, residual projections và pooling theo source. M1/M2 classifier input là 512; M3 nối visual 512 với context 512 và classifier input là 1024. Model summary MUST xác nhận logits `[222,B,81]` trước train; 81 là alphabet IAM upstream tính cả blank, không dùng kích thước HCTR `22080` in trong hình minh họa.
- **FR-019**: FWA MUST dùng cùng IAM OCR train, preprocessing, alphabet, CTC và train-only augmentation như OCR. Style extractor tạo global style bằng temporal mean của SEN sequence và local style bằng ba điểm `h(t−τ), h(t), h(t+τ)`; hai nhánh được biến đổi riêng rồi nối như Connection 2 trong paper, sau đó chiếu thành ba adaptation bias tại `b0_c1`, `b1_c1`, `b1_c2`. `τ=3`, replicate boundary, nội suy tuyến tính sang các CNN widths và hidden/projection sizes chưa được nêu cho IAM MUST được ghi là reproduction choices; τ=3 lấy từ Table 5, không khẳng định tối ưu IAM.
- **FR-020**: Joint CTC MUST cập nhật M3 recognizer, SEN convolution/map/BiLSTM encoder và Bridge. Writer-ID classifier không tham gia nhánh style; notebook giữ trọng số classifier trong checkpoint nhưng đóng băng chúng. Đây là diễn giải cụ thể cho IAM dựa trên cách gọi `ADA=True` trong code và mô tả paper về bỏ output layer SEN.
- **FR-021**: FWA MUST dùng RMSProp, initial LR `0.0005`, 400 epoch mục tiêu và CTC sum không chia theo batch. Paper nói joint training dùng chiến lược tương tự recognizer; notebook dùng batch 20 theo paper. Code IAM `train_FWA.py` đặt batch 16; khác biệt này phải hiện trong provenance. DataLoader mặc định 4 workers theo script IAM.
- **FR-022**: FWA MUST chọn checkpoint trên validation1 bằng CER thấp nhất, WER tie-break và epoch sớm hơn nếu còn hòa. Chỉ test sau khi đạt 400 epoch và checkpoint được khóa bằng SHA-256. Lịch sử MUST lưu epoch, train/validation loss, CER/WER, thời gian, peak GPU memory, run contract, hai checkpoint nguồn và hash.
- **FR-023**: Trước full training, FWA notebook MUST chạy smoke/preflight kiểm tra strict checkpoint loading, logits `[222,B,81]`, CTC feasibility, finite loss/gradient, ba adapter shapes và peak GPU memory. Notebook mặc định `MODE="preflight"`; chưa chạy Kaggle preflight thì chưa xem FWA implementation đã được runtime-verified.

### Architecture Contract

Paper chỉ vẽ kiến trúc đầy đủ HAM + Visual/Context ở Fig. 4, không có sơ đồ riêng cho ba ablation. Vì vậy M1/M2/M3 dùng chung topology HETR code-derived bên dưới, chỉ bật/tắt HAM và fusion theo ma trận. Đây là lựa chọn tái lập, không phải ba kiến trúc ablation được paper mô tả riêng.

| Thành phần | M1 | M2 | M3 |
|---|---|---|---|
| CNN trunk và hai BiLSTM | Có | Có | Có |
| BatchNorm trước ReLU trong OCR CNN | Có | Có | Có |
| HAM: SEB + SimAM/PFM placement theo source | Không | Có | Có |
| Visual/context concatenation | Không | Không | Có |
| Classifier input feature | 512 | 512 | 1024 |
| CTC loss | Có | Có | Có |

OCR trunk code-derived: stem `1→32, 3×3`; block 1 có hai conv `32→32`, residual identity; block 2 có hai conv `32→64` và projection shortcut `1×1`; block 3 có bốn conv `64/128` với hai residual sub-blocks; block 4 có `128→256→256→512→512`, hai projected residual paths và kernel `3×1`, `2×1` ở nhánh cuối. Conv stride là 1. Max pooling theo source là `3×3/s2`, `2×2/s2`, `2×2/s2`, `(2,1)/(2,1)`; height được adaptive-average-pooled trước khi tạo sequence. HAM code dùng `SELayer` tại stem/stage outputs và `SimAM` ở các activation/residual points của `HAMVisContexNN`.

OCR mapping code-derived: CNN visual tensor `[T,B,512]`; hai BiLSTM với map dimension 64 và hidden size 256 mỗi chiều tạo context `[T,B,512]`. M1/M2 đưa context thẳng vào classifier `512→V`; M3 nối visual/context thành `[T,B,1024]` rồi classifier `1024→V`. `V=81` là kích thước alphabet IAM của repo tính cả blank, không dùng kích thước HCTR `22080` in trong hình minh họa. Bài báo chỉ công bố hai BiLSTM và fusion, còn hidden sizes lấy từ code.

SEN mapping code-derived: bốn conv `1→16→32→64→128`, mỗi block một conv, pooling như FR-017, adaptive average qua chiều cao, projection `128→32`, một BiLSTM hidden128 hai chiều, mean pooling theo thời gian và FC `256→283`. Paper công bố bốn block, channel, một BiLSTM và FC; kernel, pooling và hidden sizes được ghi riêng là code-derived. Mã WIDNN upstream hiện có sáu ConvBlock và các lời gọi hiện tại truyền `batch_norm=True`; notebook dùng bốn conv và bỏ BatchNorm theo lựa chọn adaptation của đặc tả. Không mô tả cấu hình đó là nguyên trạng upstream.

FWA mapping: initialize the exact M3 recognizer and SEN encoder states from their selected IAM checkpoints. SEN produces a `[T_sen,B,256]` BiLSTM sequence; temporal mean yields global `[B,256]` style. Local context concatenates `[h(t−τ),h(t),h(t+τ)]` into `[T_sen,B,768]`. The two style branches independently map to 128 dimensions using `256→256→128` and `768→256→128`; their concatenation is 256 dimensions and three separate `256→32` adapters produce biases for `b0_c1`, `b1_c1`, `b1_c2`. Biases are linearly interpolated to widths 1751, 875 and 875 and broadcast across feature-map height. The recognizer emits `[222,B,81]`. Paper defines the separate style transformations and three adaptation layers but does not publish IAM-specific dimensions or temporal alignment; dimensions follow the IAM global Bridge/code channel sizes where possible, while tau, boundary handling and interpolation are explicit reproduction choices.


### Key Entities *(include if feature involves data)*

- **IAM partition**: Danh sách ảnh và transcript thuộc train, validation1, validation2, test; mỗi split có người viết riêng theo giao thức IAM.
- **Recognizer variant**: Một trong M1 baseline, M2 +HAM, M3 +HAM +Vis; cùng đầu vào, CTC objective và giao thức đánh giá.
- **SEN checkpoint**: Trọng số writer classifier được chọn theo accuracy trên holdout từ IAM train, kèm writer mapping và số mẫu dùng được.
- **Experiment record**: Cấu hình, seed, augmentation, split, số mẫu sau lọc, epoch được chọn, checkpoint nguồn, CER/WER và môi trường chạy.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: M1, M2 và M3 đều hoàn thành 400 epoch, có thể resume qua nhiều phiên; mỗi run chọn checkpoint bằng validation1 CER thấp nhất, WER tie-break.
- **SC-002**: Báo cáo CER/WER validation/test cho M1/M2/M3 và đối chiếu test với Bảng 6: M1 6,39%/22,03%, M2 5,64%/20,39%, M3 5,50%/19,50%; không yêu cầu trùng tuyệt đối.
- **SC-003**: SEN hoàn thành 400 epoch, chọn checkpoint bằng top-1 accuracy holdout; batch tổng64 được chia 32 mẫu cho mỗi GPU trên cấu hình hai T4 đã chọn.
- **SC-004**: Mọi số liệu truy ngược được tới config, seed, split, raw/usable counts, preprocessing/version, GPU topology, epoch và checkpoint; test không tham gia chọn checkpoint.
- **SC-005**: Deliverables gồm một notebook OCR chọn M1/M2/M3, một notebook SEN độc lập và một notebook FWA khởi tạo từ M3+SEN; FWA không nhận checkpoint M1/M2.
- **SC-006**: Không bắt đầu train chính thức trước khi smoke forward/backward, kiểm tra topology/shape, CTC feasibility, finite loss/gradient và checkpoint load/save checks đều đạt cho từng cấu hình OCR/SEN/FWA.
- **SC-007**: FWA resume chỉ chấp nhận `last.pt` khi run contract và hash hai checkpoint nguồn khớp; sau 400 epoch, checkpoint tốt nhất được khóa trước test.
- **SC-008**: Notebook FWA lưu lịch sử validation1 CER/WER, train/validation loss, runtime và peak memory; khác biệt paper/code được ghi rõ, không tuyên bố đạt Table 6 trước khi có run output.
- **SC-009**: Báo cáo FWA đối chiếu với hàng `+HAM +Vis +SEN` của Table 6 (validation CER/WER 4,40%/16,60%; test 5,30%/18,50%) như giá trị tham khảo, không phải ngưỡng pass/fail.

## Assumptions

- Trước mắt chỉ tái lập HETR tiếng Anh trên IAM; CASIA/HCTR ở ngoài phạm vi.
- Dùng các split và loader IAM trong repo tác giả làm nguồn vận hành. Lọc chỉ trạng thái `ok` vì loader ghi chú các dòng properly segmented được dùng; báo cáo số liệu raw theo Bảng 3 và số sau lọc riêng.
- Với OCR, mặc định validation1 là tập báo cáo validation và chọn checkpoint, phù hợp với mô tả “select the best model for testing” và script tác giả; validation2 không dùng nếu chưa có yêu cầu riêng.
- Với SEN, mặc định giữ holdout 500 mẫu từ train như bài báo và danh sách split của repo; sau lọc `ok` số holdout có thể thấp hơn 500. Trên cấu hình Kaggle T4x2 đã chọn, batch tổng 64 được chia 32 mẫu mỗi GPU cho các batch đầy đủ.
- Các mốc Bảng 6 là mục tiêu đối chiếu, không bảo đảm tái tạo chính xác.
- Repo tác giả chỉ hiện thực trực tiếp M3 (`HAMVisContexNN`); M1/M2 là controlled ablations tạo bằng cách tắt module trên cùng trunk.
- OCR model hidden sizes (map 64, BiLSTM 256), CTC sum reduction, alphabet, greedy decode và feature dimensions lấy từ repo; paper không công bố toàn bộ.
- Script OCR tác giả log val CER/WER và lưu mỗi epoch nhưng không chọn best; dự án chọn min CER, WER tie-break, epoch sớm hơn nếu vẫn hòa. Đây là quy tắc của lần tái lập.
- SEN chọn max writer accuracy theo code validation; paper nói chọn theo verification nhưng không nêu metric. SEN four-conv/pooling/hidden sizes là adaptation dựa trên paper + code, không phải toàn bộ cấu hình layer được paper công bố.
- Với OCR, “cut” ánh xạ shear; rotation dùng đơn vị độ và shear dùng radian theo cách gọi transform của repo. Trong `img_resize`, gate ngoài 0,5 bao hai gate trong 0,5: xác suất biên mỗi phép là 0,25, cả hai là 0,125; khi cùng được chọn thì rotation trước shear. Tác giả code dùng shear candidates sáu mức có `+0.1`; giai đoạn này theo lựa chọn paper dùng đúng năm mức được in, không thêm `+0.1`.
- Rotation/shear dùng constant border 0 và interpolation order 1 như lời gọi transform upstream; resize giữ nguyên behavior của hàm resize trong repo và version thư viện ảnh phải được lưu. Augmentation chạy trên ảnh grayscale đảo trước resize/padding; không thêm RandomAffine. SEN, validation và test không augmentation theo quyết định đã chốt.
- Pixel preprocessing theo loader: grayscale PNG, `1 - pixel/255`, float32 [0,1]; giữ tỷ lệ, thu nhỏ nếu vượt canvas, pad giữa bằng 1; không crop, center, deslant hay enhance contrast. Output canvas là `[1,124,1751]`.
- OCR vocabulary dùng đúng alphabet và thứ tự trong source tác giả, `_` blank index 0; transcript `|` đổi thành space; ký tự ngoài vocab phải báo lỗi.
- Với SEN, notebook hiện dùng data-parallel trên hai T4, global batch64 chia 32/GPU. Bài báo không nêu parallelization; run record phải lưu phương pháp thực tế. SEN không dùng BatchNorm theo lựa chọn adaptation đã chốt. Mã upstream hiện tại truyền `batch_norm=True` cho WIDNN ConvBlock, nên manifest phải ghi rõ khác biệt này.
- Paper mô tả style Connection 2 là biến đổi global/local độc lập rồi nối; code IAM `train_FWA.py` hiện chỉ triển khai global style, nên notebook bổ sung local branch theo paper.
- IAM τ chưa được công bố riêng; notebook dùng τ=3 từ Table 5 như reproduction choice, không coi đây là giá trị tối ưu trên IAM.
- Cách nội suy local style lên CNN widths và boundary replication là các lựa chọn để cụ thể hóa tensor path mà paper/code IAM không đặc tả.
- Paper nói bỏ output layer SEN ở joint stage; code gọi WIDNN ở chế độ trả style trước classifier. Notebook giữ classifier trong checkpoint nhưng đóng băng vì CTC không đi qua lớp này.
- Paper §4.3 nói joint strategy tương tự recognizer; notebook chọn batch 20 theo paper, còn batch 16 của script IAM được ghi là code discrepancy.

## Source References

- Bài báo: [`requirement/Fast writer adaptation with style extractor network for handwritten text recognition.pdf`](../../requirement/Fast%20writer%20adaptation%20with%20style%20extractor%20network%20for%20handwritten%20text%20recognition.pdf), mục 4.3 và Bảng 6.
- Audit paper–code: [`docs/PAPER_CODE_AUDIT.md`](../../docs/PAPER_CODE_AUDIT.md), đã đối chiếu trực tiếp trong repo.
- Phạm vi project: [`docs/PLAN.md`](../../docs/PLAN.md).
- Mã tác giả IAM: `external/Fast-Writer-Adaptation/model/model.py`, `train_CTC_HAM_Vis_Contex.py`, `train_WID.py`, `configure/IAM_dataset.py`, `configure/myDataset.py`, `configure/Preprocessing.py`, `utils.py`.
- Mã adaptation IAM: `external/Fast-Writer-Adaptation/train_FWA.py`; phương pháp style: Section 3, Fig. 5, Eqs. 14–20; giao thức IAM: Section 4.3 và Table 6.

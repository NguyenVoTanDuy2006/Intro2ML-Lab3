# Research: kế hoạch tái lập FAST IAM

Ngày rà soát: 2026-11-22. Phạm vi nghiên cứu gồm spec đã chốt, audit paper–code, mã tác giả, notebook Kaggle hiện có và tài liệu chính thức của Kaggle/PyTorch. Không chạy huấn luyện trong giai đoạn lập plan.

## Quyết định kỹ thuật

### 1. Tái sử dụng nguồn thay vì chạy nguyên trạng

**Decision**: Giữ `external/Fast-Writer-Adaptation/` nguyên trạng và chỉ đọc. Lấy topology/model behavior và thông tin dataset từ repo; chuyển workflow thành `train-ocr.ipynb`, `train-sen.ipynb` và `train-fwa.ipynb`. Dùng `train-senocr.ipynb` làm tham chiếu về cấu trúc/ops của Kaggle notebook, không lấy cấu hình model/train từ đó.

**Rationale**: Audit trong `docs/PAPER_CODE_AUDIT.md` ghi nhận script legacy không chạy nguyên trạng (collate/input không nhất quán, thư mục output, một lỗi Bridge và metric validation trong adaptation). Notebook hiện tại đã thay một phần các đường này để chạy trong Kaggle và có thể tiếp tục sử dụng. Mã upstream không có cờ ablation để tạo M1/M2; SEN upstream có sáu ConvBlock trong khi IAM paper yêu cầu bốn block. Việc ghi adaptation riêng giữ repo nguồn sạch, tái kiểm tra được.

**Alternatives considered**: Import thẳng `train_CTC_HAM_Vis_Contex.py`, `train_WID.py` hoặc legacy loader; loại vì lỗi đã nêu trong audit và thiếu M1/M2. Clone repo/tải code trong mỗi lần chạy Kaggle; loại vì notebook hiện có đã tự chứa helper và network access không nên là điều kiện chạy.

### 2. Định nghĩa M1–M3 bằng cùng một model trunk

**Decision**: Có chung OCR trunk và hai cờ độc lập: HAM (SEB + SimAM/PFM theo cách đặt trong source) và Visual/Context Fusion. Cấu hình `(HAM=False, fusion=False)` là M1; `(True, False)` là M2; `(True, True)` là M3. M1/M2 classifier nhận 512 chiều, M3 nhận vector nối 1024 chiều. Manifest và smoke run xác nhận tất cả layer/shape trước huấn luyện.

**Rationale**: Fig. 4 cho kiến trúc đầy đủ, paper không vẽ topology ablation riêng. Mã tác giả triển khai trực tiếp HAM+Vis và không có công tắc tắt các thành phần. Bật/tắt có kiểm soát trên cùng trunk là cách làm tái lập minh bạch nhất theo phạm vi đã chọn; đây là operationalization của project, không tuyên bố paper công bố ba sơ đồ chi tiết.

**Alternatives considered**: Dùng ba class/model copy khác nhau; loại vì dễ tạo khác biệt ngoài module đang được ablate. Giữ classifier 1024 cho M1/M2 bằng cách thêm feature giả; loại vì làm sai định nghĩa ablation và khối lượng tham số không cần thiết.

### 3. Loss và tiêu chí chọn checkpoint OCR

**Decision**: OCR tối ưu `CTCLoss(reduction="sum")` đúng script tác giả; không chia loss cho batch. Chọn checkpoint min CER trên validation1, dùng WER tie-break, rồi epoch sớm hơn nếu còn hòa. Test chỉ đánh giá checkpoint đã khóa.

**Rationale**: Script tác giả khởi tạo CTC sum, trong khi notebook hiện tại có ghi chú/chạy sum chia batch. Khác biệt phải được sửa để objective không đổi theo batch như một lựa chọn ngoài paper. Paper/script nói chọn best trên validation nhưng không khóa metric cụ thể; CER/WER tie-break là quy ước của lần tái lập đã được người dùng chốt trong spec.

**Alternatives considered**: Chọn theo val CTC loss hoặc WER; paper chưa chỉ định, CER được chọn làm metric chính nhất quán với mục tiêu HETR và bảng kết quả. Không dùng test để chọn để tránh leakage.

### 4. Augmentation OCR và preprocessing

**Decision**: Chỉ augmentation OCR train theo danh sách/đơn vị đã ghi trong spec: rotation candidates theo độ, shear candidates theo radian; thứ tự rotate rồi shear khi cả hai được chọn; áp dụng trước resize/pad; fill 0, interpolation order 1; không thêm `RandomAffine`. Validation/test và SEN tắt augmentation. Giữ grayscale invert/scale, aspect ratio và center pad bằng 1 trên canvas 124×1751.

**Rationale**: Repo có phép rotate/shear với gate lồng nhau và thêm `RandomAffine` ở Dataset; paper dùng từ “cut” trong mô tả augmentation còn code gọi phép thứ hai là shear. Spec đã chốt cách ánh xạ paper `cut` sang shear và dùng candidates đúng như paper, bỏ candidate `+0.1` chỉ có trong source. Các chi tiết xác suất/đơn vị/fill là code-derived, không được gán cho paper.

**Alternatives considered**: Dùng nguyên `RandomAffine` của notebook/source; loại vì nó thêm transform ngoài phạm vi. Augment validation/test hoặc SEN; loại vì tạo đánh giá không xác định và spec không yêu cầu.

### 5. SEN architecture, holdout và validation

**Decision**: Bốn conv blocks `1→16→32→64→128`, kernel/pooling/mapping như spec, không BatchNorm, một BiLSTM và writer classifier 283 lớp. Dùng holdout 500 dòng từ train theo split hiện có; chỉ giữ mẫu `ok` có writer xuất hiện ở train usable; chọn max top-1 accuracy trên holdout. Tắt augmentation cho train/holdout SEN.

**Rationale**: Paper IAM công bố bốn block với channel nêu trên; upstream WIDNN có sáu ConvBlock và `batch_norm=True` được truyền rõ, notebook có bốn conv nhưng cũng bật BatchNorm. Bỏ BN theo cấu hình được chốt trong spec là một adaptation cần ghi. Holdout writer phải nằm trong tập writer train vì validation1/test IAM dùng writer khác, không phù hợp đánh giá writer-ID classifier.

**Alternatives considered**: Giữ sáu conv hoặc BatchNorm đang có; loại vì không khớp topology project đã chốt. Dùng validation1/test để chọn SEN; loại vì writer mapping không đại diện các writer đó. Dùng holdout augmentation; loại để accuracy ổn định và cùng preprocessing.

### 6. Kaggle T4x2 và song song hóa

**Decision**: SEN global batch 64 trên hai GPU, 32 mẫu mỗi GPU ở batch đầy đủ. Kế thừa `DataParallel` của notebook hiện có cho scope này, ghi rõ hai GPU, tên GPU và batch chia thực tế. Giữ batch paper; đo peak VRAM/time qua batch đầy đủ trước train dài. Không tăng thành global 128 (64 mỗi GPU).

**Rationale**: Kaggle hiện công bố cấu hình T4x2 gồm hai T4, mỗi GPU 16 GB, và giới hạn notebook GPU 12 giờ; các mục này có thể thay đổi theo nền tảng/tài khoản và không đảm bảo slot GPU hay đủ thời gian cho 400 epoch. PyTorch `DataParallel` tự chia input theo batch dimension, còn DDP cần quy trình process/sampler riêng; notebook đã có DP và SEN không BatchNorm nên giữ DP tránh mở rộng scope. PyTorch khuyến nghị DDP cho hiệu năng multi-GPU, nhưng đó là lựa chọn tái cấu trúc khác, không cần cho plan này. Kiểm tra runtime là bắt buộc vì tài liệu không thể dự đoán VRAM thực tế của batch/dataloader này.

**Alternatives considered**: 64 mẫu/GPU trên hai GPU (global batch128); loại vì khác batch paper. DDP; có thể hiệu năng tốt hơn nhưng cần distributed sampler/launching/checkpoint/resume và tăng độ phức tạp cho notebook Kaggle, không cần để đạt batch64.

### 7. Giữ optimizer/update behavior rõ ràng

**Decision**: Dùng RMSProp với LR cố định đã chốt, không scheduler, không AMP và không gradient clipping. Không giữ gradient clipping 5.0 từ notebook hiện tại trừ khi sau này được thêm thành thí nghiệm riêng có nhãn.

**Rationale**: Script huấn luyện tác giả gọi `optimizer.step()` trực tiếp sau backward và không có clipping/scheduler; notebook hiện tại thêm clip 5.0. Giữ tùy chọn này sẽ thay quy trình tối ưu hóa mà không có cơ sở từ paper/code. FP32/no scheduler cũng khớp notebook hiện tại và LR cố định trong spec.

**Alternatives considered**: Giữ clip 5.0 để ổn định; loại vì không phải hành vi thấy trong script nguồn và chưa được spec chọn. Thêm AMP/scheduler; loại khỏi reproduction config vì làm thay precision hoặc learning-rate schedule.

### 8. Session và resume

**Decision**: Giữ cơ chế `best.pt`/`last.pt`, atomic save, config/source fingerprint, RNG/sampler progress và resume từ phiên Kaggle trước. Budget per-session có thể cấu hình và reserve thời gian cho checkpoint cuối; 400 epoch là tổng đích qua các phiên, không giả định một lần `Save & Run All`.

**Rationale**: Kaggle công bố thời lượng GPU session hữu hạn; notebook hiện đã có time-budget resume. Đây là điều kiện vận hành thiết yếu để nhắm 400 epoch mà không thay đổi epoch budget.

**Alternatives considered**: Chạy nguyên một lệnh 400 epoch trong một session; loại vì có nguy cơ bị ngắt do thời gian/quota và không bảo toàn progress. Thay batch/LR để chạy nhanh; loại vì làm thay cấu hình thực nghiệm.

### 9. Joint IAM adaptation FWA

**Decision**: FWA nhận checkpoint train-mode M3 và SEN; kiểm tra strict state loading, IAM fingerprint và writer map trước khi train. Dùng global/local style Connection 2 theo paper, cập nhật M3 recognizer + SEN encoder + Bridge bằng CTC, validation1 chọn CER/WER, test chỉ sau checkpoint lock.

**Paper-derived settings**: IAM §4.3 dùng ảnh `124×1751`, CTC, augmentation OCR đã chốt, batch 20, RMSProp `0.0005`, 400 epochs; paper nói joint stage dùng chiến lược tương tự recognizer. Paper Section 3/Fig. 5/Eqs. 14–20 mô tả global style và local style được biến đổi độc lập rồi nối; Table 5 cho thấy τ=3 đạt saturation trong thí nghiệm được báo cáo.

**Code-derived settings**: `train_FWA.py` sử dụng batch 16, RMSProp `0.0005`, 400 epochs, CTC sum, `num_workers=4`; Bridge hiện tại dùng global style `256→256→128` rồi ba projections `128→32`, và optimizer chứa recognizer, WIDNN, Bridge. Với `ADA=True`, WIDNN trả global style trước writer classifier nên lớp classifier không nhận gradient.

**Reproduction choices**: Dùng batch 20 theo chiến lược IAM paper dù code đặt 16; mở rộng Bridge theo paper Connection 2 bằng nhánh local ba điểm `h(t−τ),h(t),h(t+τ)`, τ=3, replicate boundary và linear interpolation vào ba CNN widths. Local branch dimension `768→256→128` và adapter `256→32` kế thừa kích thước hidden/projection/channel của Bridge trong code; paper không nêu đầy đủ dimension cho IAM. Nhánh local là paper-driven extension vì code IAM chỉ có global style. Cách này không được mô tả là chạy nguyên trạng tác giả.

**Optimizer ambiguity**: Phần mô tả method chung cho Chinese nói freeze stem recognition network trong joint optimization, nhưng IAM §4.3 nói dùng chiến lược tương tự recognition network và script IAM đưa recognizer parameters vào optimizer. Notebook chọn cách code IAM cho English: recognizer, SEN encoder và Bridge trainable; writer classifier frozen/không dùng vì không có đường CTC tới classifier.

**Alternatives considered**: Dùng global-only Bridge y nguyên `train_FWA.py` sẽ bám code nhưng bỏ local style paper, nên không chọn cho notebook paper-first. Dùng batch16 là biến thể code-faithful hơn; có thể chạy như config riêng nếu cần đối chiếu, nhưng mặc định là 20 và chênh lệch được ghi vào manifest. Không lấy checkpoint M1/M2 làm FWA input; adaptation row starts from M3+SEN.

### 10. Ranh giới với kế hoạch môn học

**Decision**: Giữ feature này ở IAM English M1–M3, SEN độc lập và joint FWA từ M3+SEN theo chỉ đạo mới nhất. CASIA/HCTR và các hạng mục rộng hơn trong `docs/PLAN.md` tiếp tục ở feature khác.

**Rationale**: Đây là phạm vi course project riêng; hoàn thành notebook/code FWA không tự động đồng nghĩa với hoàn thành training hay tái lập Table 6. Kaggle preflight và full run vẫn là acceptance tasks riêng.

**Alternatives considered**: Gộp toàn bộ roadmap course vào feature; loại vì sẽ làm mờ tiêu chí của IAM runs và kéo CASIA/HCTR vào scope.

## Nguồn đã đối chiếu

- Repo tác giả và audit local: `docs/PAPER_CODE_AUDIT.md`, `docs/PLAN.md`, `external/Fast-Writer-Adaptation/model/model.py`, `train_CTC_HAM_Vis_Contex.py`, `train_WID.py`, `configure/IAM_dataset.py`, `configure/Preprocessing.py`, `configure/myDataset.py`.
- Notebook hiện có: `notebook/train-senocr.ipynb` (23 cells), nhất là config/model/data/checkpoint/training/validation cells; thực trạng `CTC sum / batch`, `batch_norm=True` và các stage OCR/SEN/FWA được ghi ở đây.
- Tài liệu chính thức Kaggle: [Notebook documentation](https://www.kaggle.com/docs/notebooks) (accelerator/runtime/output behavior; thông số T4x2 và thời gian ghi ở trang tại lúc rà soát).
- Thông báo chính thức Kaggle về accelerator: [T4x2 remains available](https://www.kaggle.com/product-announcements/735239) (hai GPU T4, 16 GB mỗi GPU theo thông báo).
- Tài liệu chính thức PyTorch: [DataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.DataParallel.html) (chia batch dimension và gradient); [DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) (mỗi process tự chịu trách nhiệm shard input); [DDP tutorial](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html) (khuyến nghị DDP và so sánh hiệu năng).

## Giới hạn cần xác nhận ở implementation

- Kaggle GPU được cấp, tên/VRAM và thời gian session phụ thuộc môi trường; notebook phải kiểm tra runtime chứ không hardcode đảm bảo.
- Batch 20 OCR trên GPU0 và SEN batch64 trên hai GPU cần thử batch đầy đủ để biết VRAM/thời gian. Smoke batch nhỏ không đủ thay bằng chứng này.
- Topology M1/M2/M3 và SEN cần forward thật; đặc biệt manifest phải chứng minh residual dimensions, classifier input và output timestep. Không bắt đầu 400 epoch chỉ từ kiểm tra tĩnh.
- Các chi tiết augmentation/preprocessing phải được giữ trong config/log để phân biệt paper, source và quyết định dự án.

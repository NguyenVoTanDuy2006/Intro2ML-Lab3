# Contract — Điều khiển notebook, artifact và đánh giá

Áp dụng cho bộ notebook trong [plan](../plan.md). Cấu hình lỗi phải dừng trước khi ghi artifact hoàn chỉnh. Schema và tên file dưới đây là giao diện của phần triển khai dự kiến.

## Một cell cấu hình

| Field | Contract |
|---|---|
| `mode` | `smoke`, `preflight`, `pilot`, `train` hoặc `evaluate`. Default `smoke`. Profile smoke nhỏ, preflight xác minh đường chạy thật, pilot có trần số mẫu/thời gian. Full train yêu cầu cờ cho phép và report pilot đã được duyệt. |
| `scope` | `core`, `ablation` hoặc `optional`. Dùng tên này trong báo cáo để phân biệt với mã nguồn P1–P10. |
| `stage` | Notebook 02 nhận `m0`, `m1`, `align`, `dev_decode` hoặc `all`. Các notebook khác chọn stage cố định. |
| `source_root` | Thư mục chứa `src/`, `configs/chinese/` và `notebook/chinese/`. Local là repo root. Trên Kaggle dùng thư mục chứa bundle đã bung. Cell bootstrap thêm `source_root / "src"` vào đường dẫn import trước khi nạp `lab3.chinese` và ghi revision/version của bundle. |
| `data_root`, `artifact_root`, `input_artifacts` | Root rõ ràng hoặc auto-discovery nếu chỉ có một bố cục hợp lệ. Đọc dữ liệu từ ZIP hoặc file tách sẵn. Output local mặc định `artifacts/chinese/`, Kaggle `/kaggle/working/chinese/`. Input artifacts có thể nằm trên `/kaggle/input`. Không ghi ngược vào raw mount. |
| `seed`, profile và budget | Default seed 42. Profile TOML chứa caps mẫu, device, num_workers, RAM/VRAM/disk/time budget, checkpoint reserve, logical/physical batch và các knob cần audit. Env overrides `LAB3_MODE`, `LAB3_CASIA_ROOT`, `LAB3_ARTIFACT_ROOT` hỗ trợ chạy headless. Config đã resolve có provenance. |
| `run_id`, `resume`, `target_epochs`, `epochs_this_session` | ID hoặc fingerprint ổn định, resume `off`, `auto` hoặc path. Target epoch và session cap là hai tham số khác nhau. Lỗi nếu có nhiều artifact hợp lệ mà người dùng chưa chỉ định. |
| `fusion_strategy`, `tau`, `local_context`, `boundary` | `without_global`, `connection_1`, `connection_2`; integer tau 0–3. `full_window` mặc định có 200/600/1000/1400 features. `three_point` là run nhạy cảm, 200D ở tau 0 và 600D ở tau >0. `boundary=replicate` theo độ dài hợp lệ. |
| `decay_unit` (SEN) | `valid_frames_seen` mặc định hoặc `images_seen` cho dev sensitivity. Cả hai bộ đếm và optimizer steps đều được log. |
| `eval_protocol` | `casia_dev`, `icdar2013_full` hoặc `writer_support_query`. ICDAR protocols cần cờ cho phép riêng, khóa config/checkpoint và split hash. M7 không dùng query labels để fit code. |

## Interface của package

- Reader/frames trả `Sample`, train manifest và frame plan theo [data model](../data-model.md). `read_frames(sample_id)` trả ảnh `[T,1,48,48]` với frame indices và length. Feature reader trả `[T,50]` cùng frame plan.
- M0/M1 stage runner nhận train manifest, graph contract và stats shards, xuất bundle đã kiểm tra. `align(reference, features/emission_scores)` chỉ dùng ở tập train. `decode(scores, graph)` trả token IDs, path state IDs và status. Cả hai scorer GMM và CNN dùng cùng miền score và quy ước transition.
- `CNNRecognizer.forward(frames)` trả `[B_frames,K]`. `SEN.encode(frames,lengths)` trả local và global 200D, `SEN.forward` trả writer logits. `FAST.forward(frames,lengths)` trả `[B,T,K]` hoặc logits đã pack kèm index map cùng ngữ nghĩa. Chỉ frame hợp lệ được dùng để tính loss/metrics.
- M2/FAST loss tính sum và count trên frame rồi chuẩn hóa cho logical batch. SEN CE chuẩn hoá theo số ảnh của logical batch. M7 dùng sum CE theo tài liệu đối chứng.
- Mỗi stage runner ghi `run_manifest.json`, `history.json`, `preflight.json` hoặc `pilot_report.json` theo mode, output hashes và checkpoint. Một artifact chỉ được downstream đọc khi manifest đã commit và schema/hash hợp lệ.

## Kaggle release bundle

- Release staging chứa `dataset-metadata.json`, README, release `bundle-manifest.json`, và ZIP cho `nvtd1796/fast-chinese-source` (CLI profile `nvtd`). ZIP chứa notebook đã bàn giao, Python package, config, khai báo dependencies, archive-root README và file-hash manifest. Ghi revision, version và danh sách đường dẫn kèm SHA-256. Tách raw CASIA và artifacts của các run.
- Kiểm tra manifest trước khi dùng bản bung. Khi chạy ablation, đưa bundle version hoặc hash vào `run_manifest.json` cùng các hashes của config và checkpoint.

## Checkpoint, resume và nhận diện run

- `last.pt` cho neural gồm model/optimizer/scheduler, sampler permutation và committed cursor, RNG, counters, lịch sử và immutable contract. Lưu nguyên tử sau update đã commit. Dùng `best.pt` cho SEN và tùy chọn M7 khi có dev metric. M2 full chọn epoch 3, FAST giữ checkpoint epoch 1 và epoch 2 theo matrix. Classical artifacts lưu parameters và iteration hoặc phase cursor bằng array + metadata và publish đồng bộ khi đã hoàn thành một ranh giới.
- Immutable contract gồm mode train/pilot, stage, architecture, seed, split/state map/preprocessing/decoder hashes, init-checkpoint hashes, config LR và scheduler unit, data order, optimizer và precision. `auto` phải tìm đúng một checkpoint tương thích. Từ chối khác vocab/state map, fusion, context, `tau`, dependency artifact hoặc scheduler unit.
- E13 và E14 cùng một `run_id` huấn luyện. `E13` đánh dấu epoch 1, `E14` đánh dấu kết quả epoch 2. Cho phép tăng `target_epochs` từ 1 lên 2 cho E14 khi immutable contract trùng và epoch 1 đã được commit. Giữ nguyên checkpoint epoch 1 để chấm hai kết quả. Session budget có thể thay đổi. Smoke/preflight checkpoint có namespace riêng.
- History append theo committed step/epoch để resume không đếm lại samples. Checkpoint và outputs có fingerprint, metadata và revision. Dung lượng cần tính cả hai phiên bản khi ghi nguyên tử.

## Báo cáo CER

- Corpus `100 × sum(S+D+I) / sum(N)`, tính Levenshtein theo token ký tự sau NFC. Giữ punctuation/space theo spec và lưu reference gốc. Thống kê riêng raw garbage, OOV, decode failures.
- Decoder bỏ token nội bộ `line_start`, `line_end`, `short_gap`. Giữ predicted unknown là một token lỗi riêng, khác token reference OOV/raw garbage. Reference token không giải mã được biểu diễn bằng sentinel reference riêng nếu metadata xác định nó là một token gốc; lỗi parser không được âm thầm bỏ khỏi báo cáo denominator. Giữ prediction rỗng khi decode lỗi để xác định deletion.
- Một bảng full ICDAR2013 dùng cùng line IDs cho M2 và FAST. Một bảng writer support/query dùng query IDs cố định cho M2/FAST/M7, support lồng nhau từ cùng pool, hash và số writer được log. Không trộn hai bảng hoặc thay line set khi so sánh. Paper values là mốc tham chiếu.

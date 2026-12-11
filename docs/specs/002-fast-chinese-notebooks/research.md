# Phase 0 — Quyết định thiết kế

Nguồn chính gồm [spec v1.2](../../docs/chinese/FAST_Chinese_Reproduction_spec.md), [audit tiếng Trung](../../docs/chinese/CHINESE_TRAINING_AUDIT.md), [SEN IAM](../../notebook/train-sen.ipynb) và review v1.2 trong phiên làm việc. Các ngưỡng vận hành bổ sung được xem là R. Tham chiếu P1–P10 được định nghĩa tại §15 của spec.

## Notebook và môi trường

- **Decision:** Sao lại luồng thao tác của notebook SEN IAM, gồm một cell cấu hình, runtime checks, audit dữ liệu, model summary, dispatch, metrics và resume. Đặt nghiệp vụ ở package `lab3.chinese`. Dùng cấu hình cho từng môi trường và từng run.
- **Rationale:** Local có ba notebook dưới `notebook/`. File SEN tương ứng là `notebook/train-sen.ipynb`. Giải pháp này giữ giao diện quen thuộc và cho phép test phần HCTR độc lập. Phát hành notebook, Python package và config trong cùng một version trên Kaggle giúp tránh lệch phiên bản. Dùng runtime đã kiểm tra để tránh thay wheel CUDA trong phiên.
- **Alternatives considered:** Notebook tự chứa toàn bộ logic dễ gửi file lẻ nhưng làm trùng model và reader. Một notebook cho toàn pipeline dễ gặp giới hạn phiên và chạy lại công việc M0 khi thay cấu hình FAST.

## CASIA, frame plan và PCA

- **Decision:** Index ZIP member và record offset. Stream member tuần tự khi tạo manifest. Khi cần random access, giải nén member được chọn sang shard cache giới hạn. Làm một frame plan cho ảnh GMM và CNN/SEN. Fit PCA bằng số đếm, tổng và second moment float64 trên train, với thứ tự shard cố định và quy tắc dấu eigenvector được ghi lại.
- **Rationale:** ZIP nén không bảo đảm seek ngẫu nhiên rẻ. Shared centers giữ nhãn state khớp ảnh. Streaming PCA giữ dữ liệu train trong tính toán và tránh lưu tập feature 256D đầy đủ. Có thể dùng memmap 50D theo shard khi EM cần đọc lại. Project đo dung lượng trước và sau khi cache, bao gồm kích thước file checkpoint và scratch.
- **Alternatives considered:** Giải nén cả bộ hoặc lưu PNG từng frame gây áp lực đĩa và inode. Fit PCA bằng subset làm thay đổi nguồn thống kê. Hai frame extractors độc lập dễ lệch tọa độ.

## M0 và garbage

- **Decision:** Train embedded Baum–Welch trên đồ thị reference, forward/backward log-space, accumulate theo chunk, lưu theo vòng EM. Log histogram thời lượng, occupancy từng state của bốn lớp garbage, số tag raw và OOV, ảnh overlay occupancy/path, độ chồng mực ở baseline frame biên và short-gap saturation. Lưu báo cáo lỗi với mẫu cố định từ dữ liệu train/dev được phép.
- **Rationale:** Garbage có thể bị phân bổ sai dù CE hoặc likelihood hữu hạn. Cần thấy cả kết quả căn chỉnh và độ phủ state. So sánh LL/frame giữa các vòng có cùng topology/mixture structure và theo dõi biến động do growth.
- **Alternatives considered:** Chỉ theo dõi likelihood tổng có thể bỏ qua lớp hiếm. Gán nhãn frame bằng luật cứng hoặc thay Baum–Welch bằng Viterbi làm đổi bài toán.

## M1 chính xác trong ngân sách

- **Decision:** Dùng full posterior outer product 50×50 từ final M0 stats pass cho lexical state. Chạy từng cây vị trí, tính pair cost vector hoá theo chunk, cache stats và likelihood mỗi node. Giữ cost float64 dạng tam giác nén cho các cặp active và dùng priority queue nhỏ trên minima của các block. Khi merge, vô hiệu hoá entry cũ bằng generation và tính lại cặp liên quan node mới. Kiểm chứng thứ tự merge và tie-break trên fixture so với duyệt toàn bộ.
- **Rationale:** 4.854 lá tạo 11.778.231 initial pairs mỗi vị trí, 58.891.155 cả năm. Chỉ mảng float64 cost đã khoảng 90 MiB mỗi vị trí, chưa tính index, covariance, scratch và heap. Giữ nguyên eigenvalue floor/logdet và thứ tự chọn chi phí nhỏ nhất. Weighted class-mean K-means là R để giảm chi phí so với clustering trực tiếp feature frame.
- **Alternatives considered:** Heap chứa từng cặp dưới dạng object Python tốn RAM. Approximate NN hoặc diagonal covariance trong tying làm đổi criterion. Packed cache có thể được thay bằng phương án exact khác nếu differential test chứng minh cùng thứ tự merge.

## Decoder, realignment và BatchNorm

- **Decision:** Một decoder graph/scorer interface cho GMM và CNN. Forced alignment dùng reference train. Evaluate M0/M1 theo cùng dev line IDs trước M2. M2 đầu tiên dùng fixed M1 labels. Nếu dev pilot cho thấy M2 không cải thiện so với M1 trên cùng line set hoặc có lỗi alignment đáng kể, chạy nhánh CNN realignment trên train rồi chấm lại đúng dev đó. Ghi cấu hình và checkpoint riêng. Giữ epsilon mặc định `1e-5` (R) để nhất quán giữa M2/M3 và thử nghiệm ban đầu. Review ghi nhận P3 §6.4 in `10e−9` ở CNN tiền nhiệm. Giữ riêng như mốc nguồn, chỉ thử dev khi cần kiểm tra độ nhạy.
- **Rationale:** Đo trên giao thức chung cho thấy vấn đề nằm ở model, alignment hay decoder. Thí nghiệm one-pass realignment ở P3 Table 10 dùng cấu hình và LM khác, do đó pilot lấy M1/M2 dev cùng phạm vi làm đối chiếu. So sánh với 9,17% chỉ có ý nghĩa khi chạy đúng giao thức toàn bộ.
- **Alternatives considered:** Chọn pass qua test tạo rò rỉ. Đổi epsilon và realignment cùng run làm khó phân tích nguyên nhân. Decoder argmax không đủ để lấy ký tự khi nhiều ký tự chia sẻ state.

## SEN scheduler

- **Decision:** Giữ `valid_frames_seen` làm mặc định (R cho cách hiểu time steps). Tính LR dự kiến từ histogram frame/ảnh trước pilot, rồi theo dõi `images_seen`, valid frames, optimizer steps, ngưỡng tiếp theo và dev IDL theo update. Tăng bộ đếm và bước scheduler khi commit optimizer update, bao gồm mỗi ngưỡng 4M đã vượt. Test một bước vượt nhiều ngưỡng và resume ngay sát ngưỡng. Khi pilot theo frame có LR giảm mạnh và dev IDL đình trệ, chạy nhánh `images_seen` với cùng init, dữ liệu và ngân sách trên dev rồi khoá lựa chọn.
- **Rationale:** Batch 64 là số ảnh hoàn chỉnh, còn số frame thay đổi theo ảnh. Cả hai trajectory phải dựa trên dữ liệu đo được. Với gradient accumulation, cộng CE theo ảnh rồi chia cho tổng ảnh hợp lệ trong logical batch. Padding, prefetch, validation và update bị bỏ không được đếm.
- **Alternatives considered:** Đổi sang images ngay sẽ bỏ một cách hiểu hợp lý của time steps. Giữ frames mà thiếu counter/trajectory khiến LR starvation khó kiểm chứng.

## FAST và phân tích M7

- **Decision:** Dùng cùng FAST trainer cho ma trận chính với `full_window`. Tùy chọn nghiên cứu `three_point` (R) lấy `[h_{t-tau}, h_t, h_{t+tau}]` khi tau > 0 và chỉ lấy frame hiện tại khi tau = 0. Với tất cả biến thể, clamp theo độ dài thật. Lưu E13 epoch 1 và resume E14 epoch 2. M7 làm bảng support/query khác với bảng toàn bộ ICDAR2013.
- **Rationale:** Ma trận chính giữ được so sánh theo hai trục fusion × tau. Tùy chọn local thứ hai đủ kiểm giả định từ Fig. 5 trên dev. M7 cần dùng các support prefix lồng nhau và query IDs cố định để so CER giữa M2, FAST và M7 công bằng.
- **Alternatives considered:** Nhân đôi 12 run làm tăng chi phí và mờ protocol chính. Dùng CER từ query subset so trực tiếp với Table 5 hoặc Fig. 9 tạo khác biệt mẫu chấm.

## Checkpoint và tài nguyên

- **Decision:** Ghi đồng bộ checkpoint và history nguyên tử theo committed update; khi resume phục hồi cursor sampler, scheduler, RNG, optimizer, hashes và metadata. Đo thống kê tài nguyên ở preflight/pilot. M0 lưu theo vòng EM, M1 lưu theo phase/vị trí và có thể restart từ checkpoint M0. Cho phép giới hạn RAM, đĩa, VRAM, thời gian và checkpoint reserve trong config.
- **Rationale:** Fast ablation và EM có thể chạy qua nhiều phiên. Budget và phiên bản artifact ngăn trường hợp dùng nhầm vocab, data order, đơn vị LR hoặc checkpoint preflight.
- **Alternatives considered:** Chỉ lưu trọng số làm đổi optimizer/schedule. Chỉ lưu theo epoch là phương án dự phòng nếu profile chứng minh một epoch luôn vừa phiên và cả chế độ lẫn hao phí được ghi rõ.

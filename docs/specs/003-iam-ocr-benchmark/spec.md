# Feature Specification: Benchmark FAST IAM OCR Models

**Feature Branch**: `[003-iam-ocr-benchmark]`

**Created**: 2026-11-29

**Status**: Draft

**Input**: User description: "Tôi muốn viết notebook để benchmark M1, M2, M3, M4-global và M4-local sau khi train FWA xong."

## Clarifications

### Session 2026-11-29

- Q: Benchmark nên chuẩn hóa transcript và dự đoán thế nào trước khi tính CER/WER? → A: Giữ nguyên chữ hoa, dấu câu và ký tự; chỉ đổi dấu phân cách `|` trong IAM thành dấu cách. Tính WER bằng cách tách theo khoảng trắng.
- Q: Nếu một dòng test có trạng thái `ok` nhưng ảnh không đọc được hoặc transcript chứa ký tự ngoài alphabet, notebook nên xử lý thế nào? → A: Đánh dấu lượt chạy không hoàn tất, ghi rõ line ID và lỗi, không tự bỏ hoặc sửa dòng.
- Q: CER và WER nên được lưu và hiển thị theo thang điểm nào? → A: Lưu và hiển thị phần trăm trên thang 0–100.

### Session 2026-12-02

- Q: Bạn muốn notebook benchmark hỗ trợ những mode chạy nào? → A: Chỉ `preflight` và `benchmark`, bỏ `smoke`. `preflight` kiểm tra runtime, checkpoint và synthetic forward của cả năm model rồi dừng trước IAM test; `benchmark` chạy lại các kiểm tra đó rồi đánh giá toàn bộ test.

Yêu cầu đã chốt trong trao đổi trước: chỉ đánh giá accuracy bằng CER/WER; bỏ phép đo thời gian suy luận, throughput và warm-up phục vụ timing.

## User Scenarios & Testing *(mandatory)*

### User Story 1 — Xác nhận đủ checkpoint để benchmark (Priority: P1)

Sau khi huấn luyện hoàn tất, người nghiên cứu chọn checkpoint tốt nhất của M1, M2, M3, M4-global và M4-local để đánh giá trên cùng bộ IAM test.

**Why this priority**: Nếu thiếu checkpoint, checkpoint chưa khóa theo validation hoặc sai biến thể, bảng so sánh năm mô hình không đáng tin cậy.

**Independent Test**: Cung cấp đủ năm checkpoint đã chọn bằng validation và xác nhận notebook nhận đúng danh tính, cấu hình, alphabet cùng trạng thái hoàn thành của từng checkpoint trước khi đọc test set.

**Acceptance Scenarios**:

1. **Given** đủ năm checkpoint cùng manifest hợp lệ, **When** người dùng bắt đầu benchmark, **Then** notebook dùng đúng model definition và inference path của từng variant, xác nhận cấu hình M4-global/M4-local, strict-load checkpoint và hoàn tất preflight cả năm trước khi đọc IAM test.
2. **Given** thiếu checkpoint, manifest, một FWA run chưa hoàn tất, hoặc checkpoint không khớp model definition, **When** notebook kiểm tra đầu vào/preflight, **Then** notebook dừng và nêu rõ checkpoint, variant hoặc tensor nào không tương thích.
3. **Given** mode `preflight`, **When** cả năm model vượt kiểm tra, **Then** notebook lưu báo cáo preflight và dừng trước khi đọc ảnh hoặc transcript IAM test; không xuất bảng CER/WER.
4. **Given** mode `benchmark` sau một lần preflight thành công, **When** người dùng chạy notebook, **Then** notebook kiểm tra lại cả năm checkpoint và synthetic forward trước khi đánh giá test; không bỏ qua kiểm tra dựa vào kết quả cũ.

---

### User Story 2 — Đánh giá độ chính xác trên cùng tập test (Priority: P1)

Người nghiên cứu chạy cả năm mô hình trên cùng các dòng chữ viết tay IAM test để so sánh khả năng nhận dạng mà không huấn luyện lại hoặc chọn mô hình bằng test.

**Why this priority**: Mục đích chính là so sánh tác động của các kiến trúc OCR và hai biến thể FWA trên cùng dữ liệu chưa dùng để chọn checkpoint.

**Independent Test**: Chạy một lượt đánh giá trên IAM test; xác nhận mọi mô hình nhận cùng danh sách dòng ảnh và transcript, sau đó tính CER/WER từ tổng lỗi và tổng số ký tự/từ của toàn tập.

**Acceptance Scenarios**:

1. **Given** năm checkpoint đã khóa, **When** notebook đánh giá, **Then** mọi mô hình dùng cùng ảnh, transcript, tiền xử lý, alphabet, blank token và quy tắc CTC decoding.
2. **Given** toàn bộ dòng IAM test khả dụng, **When** mỗi mô hình hoàn tất, **Then** notebook ghi CER và WER theo cùng quy tắc corpus-level và cùng số mẫu đã đánh giá.
3. **Given** một mô hình lỗi khi nạp hoặc suy luận, **When** lỗi xảy ra, **Then** notebook ghi rõ mô hình và lỗi, không gán kết quả một phần thành kết quả đầy đủ của mô hình.

---

### User Story 3 — Lưu kết quả accuracy truy nguyên được (Priority: P2)

Người nghiên cứu xem bảng so sánh CER/WER của năm mô hình, đồng thời lưu dự đoán và thông tin checkpoint để có thể kiểm tra hoặc vẽ biểu đồ sau này.

**Why this priority**: Dự đoán theo từng dòng cùng tổng lỗi và mẫu số cho phép phân tích lỗi và tái tính metric mà không phải chạy lại mô hình.

**Independent Test**: Kiểm tra bảng tổng hợp, dự đoán từng dòng và run manifest; xác nhận có thể tái tính CER/WER cho từng checkpoint từ các dự đoán đã lưu.

**Acceptance Scenarios**:

1. **Given** benchmark hoàn tất, **When** người nghiên cứu mở kết quả đã lưu, **Then** có một hàng tổng hợp cho mỗi mô hình và một bản ghi dự đoán/metric cho từng dòng test.
2. **Given** các dự đoán đã lưu, **When** tái tính tổng lỗi và tổng ký tự/từ tham chiếu, **Then** CER/WER khớp bảng tổng hợp theo cùng công thức corpus-level.

## Scope Boundary

Notebook này chỉ đánh giá checkpoint đã huấn luyện. Nó không huấn luyện, fine-tune, chọn checkpoint bằng test, hoặc thay đổi cấu hình M1/M2/M3/M4. M4-local là biến thể Connection 2 với τ=3; kết quả cần được ghi là biến thể IAM do nhóm triển khai, không mặc định đồng nhất với kết quả IAM trong bài FAST.

Notebook có đúng hai mode `preflight` và `benchmark`; không có mode `smoke` hoặc `train`. Phạm vi đo chỉ gồm accuracy bằng CER/WER.

## Edge Cases

- Một hoặc nhiều checkpoint không tồn tại, chưa hoàn tất, hoặc không có manifest/hash tương ứng.
- Checkpoint có sai kiến trúc, alphabet/thứ tự ký tự, CTC blank index, dataset fingerprint hoặc style variant.
- Model definition hoặc forward path dùng cho một checkpoint khác với lúc train; state-dict key/shape không nạp strict được.
- Một trong năm model tạo số timestep, batch dimension hoặc số lớp khác dự kiến; lỗi chỉ xuất hiện ở một variant.
- M4-global và M4-local trỏ nhầm cùng một checkpoint hoặc manifest không ghi rõ global / Connection 2 với τ=3.
- IAM test có dòng `ok` không đọc được hoặc thiếu ảnh, thiếu transcript, nhãn không hợp lệ hoặc ký tự ngoài alphabet; run được đánh dấu incomplete và không được tự bỏ hay sửa dòng.
- Một mô hình không thể nạp strict hoặc sinh logits không tương thích với CTC.
- Lỗi bộ nhớ hoặc lỗi suy luận giữa lượt đánh giá khiến số mẫu của một mô hình không đầy đủ.
- Giá trị mode ngoài `preflight`/`benchmark` phải bị từ chối trước khi chạy model hoặc truy cập IAM test; không tự chuyển sang benchmark.
- Preflight thành công chỉ xác nhận khả năng chạy synthetic forward; không được báo là đã đánh giá đủ test hoặc đã xác nhận accuracy.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Notebook MUST benchmark đúng năm mô hình: M1, M2, M3, M4-global và M4-local.
- **FR-002**: Notebook MUST chỉ chạy sau khi năm checkpoint đã được chọn và khóa bằng dữ liệu validation; M4-global và M4-local phải có trạng thái train hoàn tất theo run manifest.
- **FR-003**: Notebook MUST nhận dạng từng checkpoint bằng model variant, epoch được chọn, đường dẫn/nguồn, hash và run contract; MUST từ chối checkpoint thiếu metadata hoặc không khớp biến thể.
- **FR-004**: Notebook MUST khởi tạo kiến trúc và luồng suy luận riêng khớp contract lúc train: M1 = CRNN+CTC; M2 = CRNN+HAM+CTC; M3 = CRNN+HAM+Visual/Context Fusion+CTC; M4-global = recognizer M3 + SEN encoder + global Bridge; M4-local = recognizer M3 + SEN encoder + Connection 2 Bridge với τ=3. Notebook MUST không nạp mọi checkpoint vào một model chung giả định hoặc thay checkpoint của variant này bằng variant khác.
- **FR-005**: Notebook MUST strict-load từng checkpoint vào đúng kiến trúc; xác nhận state-dict keys/shapes, classifier/alphabet mapping, CTC blank index và variant/style contract. Nếu có lỗi, notebook MUST nêu model và mismatch cụ thể rồi dừng trước khi truy cập test data.
- **FR-006**: Trước khi đọc ảnh hoặc transcript IAM test, notebook MUST preflight riêng cả năm model bằng synthetic batch 16 ảnh đúng kích thước. Trên hai GPU T4, mỗi model MUST chia batch 8/8, tạo logits hữu hạn đúng batch/class dimensions và CTC time dimension hợp lệ; M4 MUST kiểm tra thêm style/adapter path và đúng Bridge variant. Chỉ tiếp tục đánh giá test nếu cả năm preflight đều đạt.
- **FR-007**: Năm mô hình MUST được đánh giá trên cùng IAM line-level test split, cùng danh sách mẫu khả dụng, cùng transcript tham chiếu và cùng chính sách lọc status `ok`. Nếu bất kỳ dòng `ok` nào thiếu/không đọc được ảnh, thiếu transcript hoặc có ký tự ngoài alphabet, notebook MUST đánh dấu run incomplete, ghi line ID cùng lỗi trong failure report, và MUST NOT âm thầm bỏ hoặc sửa dòng đó.
- **FR-008**: Benchmark MUST dùng cùng preprocessing ảnh, kích thước 124×1751, grayscale/pixel convention, alphabet và thứ tự ký tự như lúc huấn luyện; MUST không áp dụng augmentation.
- **FR-009**: Benchmark MUST dùng cùng CTC greedy decoding và blank index cho cả năm mô hình; chuyển dấu phân cách từ `|` sang dấu cách cho transcript IAM, giữ nguyên chữ hoa, dấu câu và ký tự của transcript lẫn dự đoán, không áp dụng lowercase hoặc chuẩn hóa dấu câu, và tính WER bằng cách tách chuỗi theo khoảng trắng; không dùng language model hoặc lexicon.
- **FR-010**: Notebook MUST tính CER và WER corpus-level trên toàn bộ mẫu theo công thức phần trăm `100 × tổng lỗi edit / tổng ký tự hoặc từ tham chiếu`; MUST lưu và hiển thị metric trên thang 0–100, đồng thời báo số lỗi, mẫu số và số mẫu để metric có thể kiểm tra lại.
- **FR-011**: Notebook MUST không dùng IAM test để chọn checkpoint, điều chỉnh cấu hình, ngưỡng, decoder hoặc preprocessing. Nếu một checkpoint chưa được khóa bằng validation, benchmark phải dừng.
- **FR-012**: Notebook MUST lưu một bảng tổng hợp với model variant, checkpoint epoch/hash, số mẫu, CER, WER, số lỗi ký tự/từ và tổng ký tự/từ tham chiếu.
- **FR-013**: Notebook MUST lưu dự đoán theo từng dòng test gồm line ID, transcript chuẩn và dự đoán của từng mô hình; đồng thời lưu cấu hình benchmark, dataset fingerprint, môi trường, thiết bị và metadata checkpoint.
- **FR-014**: Notebook MUST dùng cả hai GPU T4 trong cùng topology DataParallel và batch tổng 16 (8 mẫu mỗi GPU) cho mọi model; preflight MUST xác nhận shard 8/8. Trong mode `benchmark`, mỗi model MUST chạy một lượt đánh giá accuracy; giữ các batch đã tiền xử lý trên CPU và chỉ chuyển batch đang suy luận lên GPU. Không thực hiện vòng warm-up hoặc lặp forward để đo timing.
- **FR-015**: Notebook MUST chỉ đánh dấu một mô hình hoàn tất khi đã đánh giá đủ toàn bộ mẫu test khả dụng; kết quả dở dang phải được đánh dấu incomplete và không được đưa vào bảng so sánh cuối.
- **FR-016**: Kết quả MUST bao gồm ghi chú rằng M4-local dùng Connection 2 với τ=3 trên IAM và là biến thể mở rộng; không gắn nhãn là kết quả paper nếu protocol/cấu hình khác.

- **FR-017**: Notebook MUST có một cấu hình mode nhận đúng hai giá trị `preflight` và `benchmark`. Mode `preflight` MUST kiểm tra runtime, nguồn/contract checkpoint, strict-load và synthetic forward cả năm model theo FR-005/FR-006, lưu báo cáo preflight cùng mode và trạng thái đạt/lỗi trong run manifest, rồi dừng trước IAM test. Mode `benchmark` MUST chạy lại toàn bộ preflight trước khi đánh giá đủ test và lưu kết quả theo FR-012/FR-013. Mode không hợp lệ MUST bị từ chối trước model execution hoặc test access. Preflight thành công MUST không tạo bảng tổng hợp CER/WER hoặc được gắn trạng thái benchmark hoàn chỉnh.

### Key Entities

- **Run mode**: `preflight` xác nhận runtime/checkpoint/synthetic forward và dừng trước test; `benchmark` xác nhận lại rồi đánh giá toàn bộ test. Mode được lưu trong run manifest.
- **OCR model variant**: Một trong năm biến thể M1, M2, M3, M4-global hoặc M4-local cùng kiến trúc/style identity.
- **Selected checkpoint**: Trọng số được khóa theo validation, kèm epoch, hash, run contract và nguồn huấn luyện.
- **IAM test line**: Ảnh dòng, line ID, transcript tham chiếu, status và thành viên test split.
- **Prediction record**: Dự đoán của một model variant cho một IAM test line cùng metric lỗi của mẫu đó.
- **Benchmark result**: Metric CER/WER corpus-level theo phần trăm thang 0–100, tổng lỗi và mẫu số, số lượng mẫu và provenance checkpoint của một mô hình; metric được tính bằng `100 × tổng lỗi edit / tổng ký tự hoặc từ tham chiếu`.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Một lần benchmark hoàn chỉnh đánh giá đủ cả năm mô hình trên cùng toàn bộ 1.480 dòng test khả dụng sau lọc status `ok`, hoặc báo rõ nếu fingerprint/split đã thay đổi.
- **SC-002**: Cả năm kiến trúc strict-load đúng checkpoint tương ứng và vượt preflight độc lập với synthetic global batch 16; mỗi model tạo logits hợp lệ và xác nhận shard 8/8 trên hai GPU T4 trước khi notebook truy cập IAM test.
- **SC-003**: Với mỗi mô hình, CER/WER được truy nguyên về tổng lỗi, tổng ký tự/từ tham chiếu và đúng số mẫu; mọi mô hình dùng cùng tập transcript.
- **SC-004**: Kết quả cuối có đúng năm hàng mô hình và mỗi hàng gắn với checkpoint epoch/hash đã khóa trên validation.
- **SC-005**: Có bản ghi dự đoán cho từng mô hình và từng dòng test đã đánh giá, đủ để tái tính metric và phân tích lỗi.
- **SC-006**: Mode `preflight` kết thúc sau kiểm tra cả năm model, lưu báo cáo preflight/run manifest và không đọc ảnh hoặc transcript IAM test hay xuất bảng CER/WER. Mode `benchmark` chỉ xuất bảng năm hàng sau khi kiểm tra lại và hoàn tất đánh giá toàn tập; mỗi model chạy một lượt accuracy với batch tổng 16 trên hai GPU T4.
- **SC-007**: Khi bất kỳ checkpoint nào chưa hoàn tất, không tương thích hoặc không thể đánh giá toàn tập, notebook không công bố bảng năm mô hình như benchmark hoàn chỉnh.

## Assumptions

- Các checkpoint tốt nhất của M1, M2, M3, M4-global và M4-local đều đã được huấn luyện xong, chọn trên validation1 và có manifest/hash đi kèm trước khi dùng notebook này.
- Dataset IAM giữ nguyên split theo repo tác giả; số 1.480 là số dòng test `ok` theo audit hiện tại và phải được xác nhận lại bằng fingerprint/audit lúc chạy.
- M1/M2/M3 và hai checkpoint FWA dùng cùng alphabet, blank index, preprocessing và greedy CTC decoder. Nếu contract không khớp, benchmark dừng thay vì âm thầm chuyển đổi.
- Thước đo chính là CER và WER corpus-level; paper Table 6 dùng làm mốc tham khảo, không phải điều kiện phải khớp tuyệt đối.
- Accuracy được đánh giá bằng CER/WER; không yêu cầu latency, throughput hoặc timing trong output.
- Kaggle cấp cả hai GPU Tesla T4; notebook dùng DataParallel với global batch 16, 8 mẫu mỗi GPU. Nếu thiếu một GPU, preflight dừng trước test thay vì tự đổi sang một cấu hình khác.
- Khi chọn mode `benchmark`, notebook chạy toàn bộ IAM test một lượt và lưu kết quả đủ để vẽ/so sánh sau; người dùng sẽ phân tích đồ thị ở bước tiếp theo. Mode `preflight` chỉ kiểm tra khả năng chạy trước test.

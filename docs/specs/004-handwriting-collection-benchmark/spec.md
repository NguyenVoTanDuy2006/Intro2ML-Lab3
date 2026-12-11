# Feature Specification: Benchmark Handwriting Collection with Five OCR Models

**Feature Directory**: `specs/004-handwriting-collection-benchmark`

**Created**: 2026-12-03

**Status**: Draft

**Input**: User description: "Tôi muốn viết 1 notebook để benchmark 5 mô hình M1 -> M4 g/c trên toàn bộ tập dataset vừa tạo; dùng lại cấu trúc và flow của notebook benchmark IAM, đổi cách đọc dataset và chỉnh sửa thêm nếu cần. Bỏ những nhãn nào là tiếng Đức."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Kiểm tra năm checkpoint trước khi đánh giá (Priority: P1)

Người nghiên cứu gắn bộ checkpoint đã dùng cho benchmark IAM, chọn mode và kiểm tra đủ năm mô hình trước khi đánh giá collection mới.

**Why this priority**: Bảng so sánh chỉ có ý nghĩa khi mỗi biến thể dùng đúng checkpoint đã khóa và cùng điều kiện suy luận.

**Independent Test**: Chạy mode `preflight` với đủ checkpoint và không gắn collection; xác nhận cả năm mô hình được kiểm tra và có báo cáo đạt hoặc lỗi cụ thể.

**Acceptance Scenarios**:

1. **Given** checkpoint hợp lệ của M1, M2, M3, M4-global và M4-local, **When** chạy `preflight`, **Then** notebook kiểm tra danh tính, nguồn chọn checkpoint, khả năng nạp và suy luận của từng mô hình, lưu báo cáo rồi dừng trước khi đọc collection.
2. **Given** thiếu checkpoint hoặc checkpoint sai biến thể/chưa khóa, **When** kiểm tra đầu vào, **Then** notebook báo mô hình cùng nguyên nhân và không bắt đầu đánh giá collection.
3. **Given** mode `benchmark`, **When** bắt đầu một lượt mới, **Then** notebook kiểm tra lại cả năm mô hình ngay trong lượt đó trước khi đọc dữ liệu đánh giá.
4. **Given** mode ngoài `preflight` và `benchmark`, **When** bắt đầu, **Then** notebook từ chối cấu hình trước suy luận hoặc đọc collection.

---

### User Story 2 - Đánh giá toàn bộ mẫu tiếng Anh có nhãn (Priority: P1)

Người nghiên cứu dùng các checkpoint IAM đã khóa để đo khả năng nhận dạng trên collection CVL và WashingtonDB mới tạo, loại các mẫu tiếng Đức và xem rõ mẫu nào được chấm hoặc không thể chấm.

**Why this priority**: Đây là đánh giá trên dataset bổ sung cho Lab 3; cần đủ độ bao phủ mà không đưa nhãn sai định dạng hoặc mẫu không có transcript vào metric.

**Independent Test**: Đối chiếu toàn bộ manifest với báo cáo độ bao phủ và danh sách đánh giá; xác nhận mọi mẫu được phân loại đúng một lần, năm mô hình có cùng danh sách và có thể tái tính CER/WER.

**Acceptance Scenarios**:

1. **Given** collection hiện tại có 122.135 ảnh, **When** audit, **Then** notebook ghi nhận đủ số ảnh, loại 18.476 mẫu thuộc văn bản tiếng Đức CVL mã `6`, xác định 101.044 ảnh dòng/từ tiếng Anh có nhãn để chấm và ghi lý do cho 2.615 mẫu còn lại.
2. **Given** một dòng hoặc từ thuộc văn bản CVL tiếng Đức nhưng không chứa umlaut, **When** lọc ngôn ngữ, **Then** mẫu vẫn bị loại theo văn bản gốc; mọi cấp ảnh của cùng văn bản nhận cùng quyết định.
3. **Given** câu tiếng Anh có tên riêng chứa `ä` hoặc `ü`, **When** đánh giá, **Then** mẫu được giữ, transcript giữ nguyên ký tự và lỗi nhận dạng được tính vào metric.
4. **Given** nhãn WashingtonDB dùng dấu phân cách và token lịch sử, **When** chuẩn bị tham chiếu, **Then** notebook chuyển theo quy tắc đã công bố trước suy luận, lưu cả nhãn gốc và nhãn dùng chấm; token chưa có cách chuyển xác định khiến lượt chạy dừng với sample ID cụ thể.
5. **Given** tất cả mẫu đánh giá hợp lệ, **When** chạy cả năm mô hình, **Then** mỗi mô hình nhận đúng cùng danh sách ảnh/tham chiếu một lần, gồm cả train/test CVL và toàn bộ WashingtonDB; không nhân bản mẫu theo bốn fold.
6. **Given** ảnh đã được chọn để chấm bị thiếu/hỏng hoặc có nhãn không đọc được, **When** audit hoặc suy luận, **Then** lượt chạy được đánh dấu chưa hoàn tất với sample ID và nguyên nhân; mẫu không bị âm thầm bỏ.

---

### User Story 3 - Đọc kết quả và truy nguyên độ bao phủ (Priority: P2)

Người nghiên cứu nhận bảng accuracy của năm mô hình cùng dự đoán và báo cáo dữ liệu để sử dụng trong báo cáo Lab 3 hoặc phân tích lỗi sau này.

**Why this priority**: Collection chứa ảnh dòng và ảnh từ của cùng nội dung; bảng kết quả phải cho thấy khác biệt nguồn/cấp ảnh và không che khuất ảnh bị loại.

**Independent Test**: Tái tính metric từ dự đoán, đối chiếu số mẫu từng nhóm với audit, rồi xác nhận checkpoint và quy tắc xử lý được ghi trong hồ sơ lượt chạy.

**Acceptance Scenarios**:

1. **Given** benchmark hoàn tất, **When** mở kết quả, **Then** có đúng năm hàng tổng hợp toàn bộ mẫu đủ điều kiện và bốn nhóm nguồn/cấp ảnh cho mỗi mô hình: CVL line, CVL word, WashingtonDB line, WashingtonDB word.
2. **Given** kết quả từng nhóm và toàn bộ collection, **When** tái tính từ tổng lỗi và mẫu số đã lưu, **Then** CER/WER khớp dự đoán của từng mẫu; kết quả tổng được ghi rõ là tổng hợp các cấp ảnh có nội dung chồng lặp.
3. **Given** một mô hình lỗi giữa lượt đánh giá, **When** xem đầu ra, **Then** có hồ sơ lỗi và tiến độ; không có bảng năm mô hình gắn nhãn hoàn tất.

### Edge Cases

- Kaggle đưa dữ liệu dưới dạng đã giải nén, archive còn nguyên hoặc có thêm một lớp thư mục; phải nhận đúng collection và kiểm tra đường dẫn tương đối trước đánh giá.
- Có nhiều bản collection/checkpoint hợp lệ cùng được gắn; phải yêu cầu đường dẫn tường minh thay vì tùy chọn bản đầu tiên.
- Manifest có ID trùng giữa nguồn hoặc các tên khác nhau dùng chung annotation ID; định danh mẫu phải phân biệt bằng nguồn và đường dẫn ảnh.
- Metadata, manifest, số lượng ảnh hoặc nội dung nhãn thay đổi so với snapshot đã ghi nhận; phải báo sai khác trước suy luận và không tiếp tục như cùng phiên bản.
- Văn bản tiếng Đức không có ký tự đặc trưng; tiếng Anh chứa tên riêng gốc Đức; không phân loại ngôn ngữ chỉ bằng một số ký tự.
- CVL có ảnh trang chỉ mang annotation từng từ, ảnh cropped dùng tọa độ trang gốc, hoặc dòng khớp nhiều vùng XML; không tự ghép transcript/trích đoạn để tạo mẫu đánh giá mới.
- WashingtonDB có token đặc biệt không thể diễn giải chắc chắn; không chấm trực tiếp chuỗi token như chữ viết thông thường và không đoán/xóa token.
- Tham chiếu có ký tự ngoài alphabet của checkpoint; phải giữ mẫu và tính lỗi, không đổi alphabet hoặc loại mẫu chỉ vì ký tự đó.
- Ảnh cuối cùng tạo batch nhỏ hơn batch cấu hình; vẫn phải có đúng một dự đoán cho mỗi mẫu và đúng thứ tự định danh.
- Collection lớn hơn IAM; không được yêu cầu giữ toàn bộ tensor ảnh đã tiền xử lý trong RAM hoặc VRAM để hoàn tất benchmark.
- CER/WER có thể vượt 100% khi nhiều lỗi chèn; không cắt giá trị về 100%.
- Mất GPU, thiếu dung lượng giải nén/ghi output, hết bộ nhớ hoặc lỗi giữa lượt phải có trạng thái chưa hoàn tất và nguyên nhân rõ ràng.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Phải bổ sung một notebook benchmark collection mới, giữ trình tự và trải nghiệm của `notebook/benchmark-iam-ocr.ipynb`: cấu hình → định nghĩa mô hình → kiểm tra checkpoint/preflight → audit/chuẩn bị dataset → suy luận/chấm → lưu kết quả. Notebook IAM hiện có tiếp tục dùng được cho giao thức IAM.
- **FR-002**: Phải đánh giá đúng M1, M2, M3, M4-global và M4-local. M4-local tương ứng Connection 2 với τ=3 trong benchmark IAM; cách viết g/c của yêu cầu được hiểu là hai biến thể global/local hiện có.
- **FR-003**: Phải tái sử dụng danh tính kiến trúc, đường suy luận, alphabet/blank, tiền xử lý và bằng chứng khóa checkpoint của benchmark IAM. Mọi checkpoint phải được chọn trước bằng validation IAM, có nguồn, epoch, hash và contract truy nguyên được; không thay đổi trọng số, thống kê chuẩn hóa hoặc chọn checkpoint bằng collection mới.
- **FR-004**: Phải có đúng hai mode `preflight` và `benchmark`, mặc định `preflight`. Mode preflight kiểm tra runtime, checkpoint và suy luận tổng hợp cả năm mô hình rồi lưu báo cáo và dừng trước đọc collection. Mode benchmark thực hiện lại toàn bộ kiểm tra rồi mới audit và chấm. Giá trị khác phải bị từ chối.
- **FR-005**: Phải dùng điều kiện thực thi tương ứng notebook IAM: hai GPU T4, batch tổng 16 và chia 8/8 trong kiểm tra batch đầy đủ; xử lý batch cuối không đủ mẫu mà không mất/trùng mẫu. Mỗi mô hình chỉ chạy một lượt accuracy; không yêu cầu đo tốc độ.
- **FR-006**: Phải đọc collection từ manifest và metadata đã tạo, hỗ trợ gói Kaggle cùng nội dung đã giải nén, giữ đường dẫn nguồn tương đối. Phải nhận đúng một root hoặc dùng root người dùng chỉ định; không tự thay bằng IAM hay dataset khác.
- **FR-007**: Phải audit toàn bộ 122.135 bản ghi snapshot hiện tại, ghi fingerprint, thống kê theo nguồn/cấp ảnh/split/nhãn/ngôn ngữ và phân mỗi mẫu vào đúng một trạng thái: đủ điều kiện, loại vì tiếng Đức, hoặc không thể chấm với lý do cụ thể. Snapshot khác phải được phát hiện trước suy luận; thay snapshot cần cấu hình và bằng chứng phiên bản mới tường minh.
- **FR-008**: Phải loại toàn bộ mẫu CVL và CVL cropped thuộc văn bản *Faust* (mã văn bản `6`) theo ngôn ngữ văn bản gốc, bao gồm từ tiếng Đức trùng cách viết tiếng Anh. Không dùng umlaut làm tiêu chí duy nhất. Giữ các văn bản tiếng Anh khác dù có tên riêng chứa dấu. Ghi quy tắc, bằng chứng nguồn, số lượng và định danh mẫu bị loại; không sửa/xóa dữ liệu nguồn.
- **FR-009**: Tập chấm mặc định phải chứa mọi ảnh line/word tiếng Anh có nhãn rõ ràng, gồm tất cả split gốc. Với snapshot hiện tại có 101.044 mẫu: 10.980 CVL line, 84.514 CVL word, 656 WashingtonDB line và 4.894 WashingtonDB word. Không lọc ngẫu nhiên, chỉ lấy test hoặc loại ký tự ngoài alphabet. Cả năm mô hình dùng cùng danh sách, tham chiếu và thứ tự cố định.
- **FR-010**: Phải ghi nhận ảnh page/cropped_page chưa có transcript toàn ảnh và dòng thiếu/mơ hồ nhãn trong audit, không đưa vào mẫu số CER/WER. Không tự thêm bước nhận dạng trang, tách trang hoặc ghép nhãn. Sau lọc tiếng Đức, snapshot hiện tại còn 2.588 ảnh trang và 27 dòng thiếu transcript không chấm được; các mẫu này phải được liệt kê đầy đủ.
- **FR-011**: Phải có quy tắc chuyển nhãn WashingtonDB sang văn bản tham chiếu công bố và cố định trước suy luận: phân biệt dấu tách ký tự, dấu tách từ, dấu câu, chữ số và token lịch sử. Mỗi token đặc biệt phải có ánh xạ hoặc quyết định xử lý có căn cứ; gặp token chưa xác định phải dừng. Lưu nhãn nguồn, tham chiếu sau chuyển và phiên bản quy tắc. Không lowercase, bỏ dấu câu, chuyển âm tên riêng hoặc sửa theo dự đoán.
- **FR-012**: Phải giữ ký tự tham chiếu ngoài khả năng xuất của checkpoint trong phép chấm và báo thống kê tương ứng. Các mẫu này không cần mã hóa thành target huấn luyện để tính accuracy. Không thay classifier/alphabet nhằm thích nghi với dữ liệu mới.
- **FR-013**: Phải giữ tiền xử lý và quy tắc giải mã đã dùng trong benchmark IAM, không augmentation; dùng cùng quy tắc cho cả năm mô hình. Những thay đổi bắt buộc do định dạng TIFF/PNG hoặc nhãn nguồn phải được ghi rõ mà không thay đổi quy ước đầu vào checkpoint.
- **FR-014**: Phải tính CER/WER theo `100 × tổng lỗi edit / tổng ký tự hoặc từ tham chiếu`, WER tách theo khoảng trắng, giữ case và dấu câu; lưu lỗi, mẫu số, số mẫu, không lấy trung bình tỷ lệ từng ảnh và không cắt tỷ lệ khi vượt 100%.
- **FR-015**: Phải xuất bảng tổng toàn collection đủ điều kiện gồm đúng năm mô hình và bảng theo bốn nhóm nguồn/cấp ảnh gồm 20 hàng mô hình/nhóm. Mỗi hàng phải có checkpoint epoch/hash, số mẫu, CER/WER, lỗi và mẫu số. Giữ split gốc trong dự đoán để có thể tổng hợp lại; WashingtonDB không được nhân mẫu theo số fold.
- **FR-016**: Phải lưu dự đoán từng mẫu/mô hình với định danh duy nhất, nguồn, cấp ảnh, split/fold gốc, ngôn ngữ, nhãn nguồn, tham chiếu dùng chấm, dự đoán và lỗi. Lưu thêm báo cáo độ bao phủ, danh sách không chấm được/bị loại, báo cáo preflight và hồ sơ cấu hình/runtime/checkpoint/dataset.
- **FR-017**: Phải dùng bộ nhớ ảnh giới hạn theo batch trong quá trình đánh giá, không giữ toàn collection ảnh đã biến đổi trong RAM/VRAM. Không giữ đồng thời năm mô hình trên GPU như một điều kiện để chạy. Phải hiển thị tiến độ theo mô hình và số mẫu đã xử lý.
- **FR-018**: Chỉ được công bố kết quả hoàn tất khi năm mô hình đều bao phủ đúng toàn bộ danh sách đủ điều kiện. Ảnh/nhãn lỗi ngoài các loại đã khai báo, thiếu dự đoán, logits không hợp lệ hoặc lỗi runtime phải tạo báo cáo lỗi có model/sample/stage/tiến độ và trạng thái chưa hoàn tất; kết quả một phần không được mang nhãn đầy đủ. Mỗi lượt phải có thư mục kết quả riêng, tránh ghi đè lượt trước.
- **FR-019**: Phải ghi rõ đây là đánh giá chuyển dataset với checkpoint huấn luyện IAM và lọc tiếng Đức, không fine-tune hay hiệu chỉnh BatchNorm trên collection. Báo cáo phải nêu kết quả tổng có nội dung chồng lặp giữa ảnh dòng/từ và không tương đương một test set gồm mẫu độc lập hoặc kết quả FAST công bố. Việc đánh giá mọi split không được dùng để chọn hay điều chỉnh checkpoint.

### Key Entities *(include if feature involves data)*

- **Model variant / locked checkpoint**: Một trong năm biến thể cùng danh tính, trọng số, epoch chọn trên validation, hash và bằng chứng hoàn tất huấn luyện.
- **Collection snapshot**: Manifest, metadata, nguồn, version/fingerprint, cấu trúc đường dẫn và toàn bộ inventory ảnh.
- **Source sample**: Định danh nguồn và đường dẫn ảnh duy nhất, cấp ảnh, parent, split/fold gốc, nhãn nguồn, trạng thái nhãn và ngôn ngữ văn bản.
- **Coverage decision**: Một quyết định duy nhất cho mỗi mẫu: chấm, tiếng Đức, hoặc không thể chấm; kèm lý do và bằng chứng.
- **Reference conversion policy**: Quy tắc biến nhãn nguồn thành tham chiếu đọc được, nhất là token WashingtonDB; được khóa trước suy luận và có phiên bản.
- **Prediction / score**: Dự đoán của một mô hình cho một mẫu cùng tham chiếu, tổng lỗi và mẫu số ký tự/từ.
- **Benchmark run / result**: Mode, trạng thái, cấu hình, nguồn checkpoint/dataset, tiến độ, lỗi hoặc các bảng accuracy hoàn chỉnh có thể tái tính.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Báo cáo độ bao phủ giải trình được 100% trong 122.135 mẫu hiện tại, không trùng hoặc bỏ sót: 18.476 mẫu tiếng Đức, 101.044 mẫu được chấm và 2.615 mẫu không thể chấm vì cấp ảnh/nhãn.
- **SC-002**: Một lượt hoàn chỉnh tạo đúng 505.220 dự đoán, tương ứng năm mô hình × 101.044 mẫu đủ điều kiện; mọi mô hình có cùng danh sách tham chiếu và không chứa mẫu văn bản tiếng Đức.
- **SC-003**: Có năm hàng accuracy tổng và 20 hàng theo nguồn/cấp ảnh; CER/WER của mọi hàng có thể tái tính từ dự đoán, tổng lỗi và mẫu số đã lưu.
- **SC-004**: 100% nhãn WashingtonDB được chuyển theo quy tắc đã công bố, hoặc lượt chạy dừng và chỉ rõ token/sample chưa xử lý; không có mẫu bị mất vì nhãn ngoài alphabet.
- **SC-005**: Preflight xác nhận đủ năm checkpoint và dừng trước đọc collection, có báo cáo readiness và không xuất metric accuracy. Benchmark kiểm tra mới và chỉ mang trạng thái hoàn tất sau đủ cả năm mô hình.
- **SC-006**: Mỗi lượt hoàn tất truy nguyên được danh tính năm checkpoint, snapshot dữ liệu, quy tắc ngôn ngữ/chuyển nhãn, cấu hình và dự đoán; lỗi giữa lượt có thông tin đủ để xác định model và mẫu/giai đoạn liên quan.

## Assumptions

- Gói dữ liệu là collection CVL 1.1, CVL cropped và WashingtonDB v1.0 đã tạo tại `data/newDataset/`, nhãn collection `tập gốc`; Kaggle ref dự kiến là `nvtd1796/lab3-handwriting-recognition-collection`. Dataset có thể cần upload hoàn tất trước khi chạy; việc upload không thuộc feature này.
- Checkpoint đầu vào là cùng bộ đã khóa của benchmark IAM hiện tại (`nvtd1796/iam-fast-fwa-checkpoints`, phiên bản 13 theo notebook hiện tại). Không lựa chọn lại epoch trên collection mới.
- Yêu cầu "toàn bộ tập" được hiểu là audit mọi bản ghi và chấm tất cả ảnh dòng/từ có nhãn rõ ràng sau loại tiếng Đức; chưa bổ sung nhận dạng nguyên trang vì checkpoint hiện có và giao thức IAM nhận ảnh dòng.
- Mã văn bản `6` của CVL là đoạn tiếng Đức *Faust*; các văn bản khác được giữ theo ngôn ngữ tiếng Anh của đoạn gốc, kể cả từ/tên riêng chứa dấu. Mapping được kiểm tra bằng readme CVL và nhãn mẫu trước khi khóa snapshot đánh giá.
- Quyết định loại tiếng Đức được áp dụng trong notebook benchmark; manifest, archive và dữ liệu gốc giữ nguyên để truy nguyên.
- Nhãn WashingtonDB giữ ký hiệu lịch sử trong dữ liệu nguồn. Giai đoạn lập kế hoạch phải xác định đầy đủ ánh xạ có căn cứ trước khi triển khai benchmark; nhãn không thể giải nghĩa chắc chắn là lỗi cần giải quyết, không phải lý do âm thầm giảm tập chấm.
- Đánh giá mọi split với checkpoint IAM cố định là đánh giá chuyển dataset; không huấn luyện, fine-tune, lựa chọn checkpoint hay điều chỉnh quy tắc theo điểm trên collection này.
- Phạm vi accuracy chỉ gồm CER/WER, kế thừa yêu cầu người dùng trước đó; không có mục tiêu latency/throughput hay cam kết đạt một mức CER/WER cụ thể.
- Constitution hiện tại còn là template chưa điền; dùng các hướng dẫn repository và giao thức benchmark IAM đã chốt làm ràng buộc hiện hành.

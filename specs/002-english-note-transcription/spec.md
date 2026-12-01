# Feature Specification: English Handwritten Note Transcription

**Feature Branch**: `[Application]`

**Created**: 2026-12-01

**Status**: Draft

**Input**: User description: “Số hóa ghi chú viết tay tiếng Anh, không đăng nhập. Người dùng tải một hoặc nhiều ảnh JPG/PNG đã cắt sẵn, mỗi ảnh chứa một dòng chữ. Người dùng xem trước ảnh, xem bản chép cạnh từng ảnh và có thể sửa, sao chép hoặc tải TXT theo thứ tự ảnh. Nếu một ảnh lỗi, cho thử lại riêng ảnh đó và giữ các kết quả đã sửa.”

## Clarifications

### Session 2026-12-01

- Q: Mỗi lượt tải cần hỗ trợ tối đa bao nhiêu ảnh? → A: Tối đa 10 ảnh mỗi lượt.
- Q: Nếu còn ảnh đang xử lý hoặc bị lỗi, tệp TXT nên xử lý các dòng đó như thế nào? → A: Giữ một dòng cho mỗi ảnh; dòng lỗi hoặc đang xử lý để trống.
- Q: Bạn muốn đặt mức chính xác tối thiểu nào cho bản chép ban đầu trước khi người dùng chỉnh sửa? → A: Không đặt ngưỡng số; mỗi ảnh cần có bản chép để sửa hoặc báo lỗi rõ ràng.
- Q: Với nhóm tối đa 10 ảnh, cần tối đa bao lâu để mỗi ảnh có bản chép hoặc thông báo lỗi? → A: Không đặt thời hạn tổng; hiển thị trạng thái từng ảnh và kết quả ngay khi sẵn sàng.
- Q: Có cho phép gửi ảnh ghi chú đến dịch vụ nhận dạng do một bên thứ ba vận hành không? → A: Không gửi ảnh cho bên thứ ba.

### Session 2026-12-02

- Q: Sau khi người dùng tải ảnh, ứng dụng nên giữ ảnh và bản chép trong bao lâu? → A: Chỉ giữ trong phiên hiện tại; xóa khi tải lại hoặc rời trang.
- Q: Ứng dụng nên chấp nhận tối đa bao nhiêu dung lượng cho mỗi ảnh? → A: Tối đa 25 MB mỗi ảnh.

## User Scenarios & Testing *(mandatory)*

### User Story 1 — Tải ảnh và xem bản chép (Priority: P1)

Người dùng có một hoặc nhiều ảnh đã cắt theo từng dòng chữ viết tay tiếng Anh và muốn chuyển nội dung thành văn bản có thể chỉnh sửa mà không cần đăng nhập.

**Why this priority**: Đây là luồng cốt lõi giúp người dùng số hóa ghi chú từ ảnh.

**Independent Test**: Mở ứng dụng khi chưa đăng nhập, tải một nhóm ảnh gồm nhiều ảnh JPG và PNG theo thứ tự xác định, rồi kiểm tra từng ảnh có bản xem trước và kết quả hoặc trạng thái lỗi tương ứng.

**Acceptance Scenarios**:

1. **Given** người dùng chưa đăng nhập và chọn ba ảnh hợp lệ theo thứ tự A, B, C, **When** người dùng thêm ảnh vào nhóm ảnh, **Then** ứng dụng không yêu cầu đăng nhập và hiển thị ảnh xem trước theo đúng thứ tự A, B, C trước khi hoặc trong khi nhận dạng diễn ra.
2. **Given** một số ảnh vẫn đang xử lý trong khi ảnh khác đã hoàn tất, **When** một ảnh hoàn tất, **Then** ứng dụng hiển thị bản chép hoặc lỗi của ảnh đó ngay mà không cần chờ các ảnh còn lại; trạng thái các ảnh khác vẫn được cập nhật riêng.
3. **Given** nhóm ảnh có ảnh hợp lệ cùng ảnh không hỗ trợ hoặc không đọc được, **When** người dùng gửi nhóm ảnh, **Then** ảnh hợp lệ vẫn được xử lý và ảnh có vấn đề được chỉ rõ riêng, không làm lệch kết quả của ảnh khác.
4. **Given** nhóm ảnh đã có 10 ảnh, **When** người dùng cố thêm ảnh thứ 11 vào cùng nhóm, **Then** ứng dụng không thêm ảnh đó và thông báo người dùng có thể bắt đầu nhóm mới để tải thêm ảnh.
5. **Given** ảnh ghi chú được đưa vào xử lý, **When** ứng dụng tạo bản chép, **Then** ảnh và nội dung không được gửi đến dịch vụ nhận dạng do bên thứ ba vận hành.

---

### User Story 2 — Sửa và lấy văn bản theo thứ tự ảnh (Priority: P1)

Người dùng rà lại bản chép, sửa lỗi nhận dạng, sao chép nội dung cần dùng hoặc tải toàn bộ kết quả thành tệp TXT theo thứ tự ảnh ban đầu.

**Why this priority**: Chỉnh sửa và lấy văn bản là bước cần thiết để biến kết quả nhận dạng thành ghi chú có thể sử dụng.

**Independent Test**: Nhận dạng một nhóm ảnh có ít nhất ba ảnh, sửa bản chép ở ảnh thứ hai, rồi sao chép và tải TXT để xác nhận nội dung đã sửa được giữ đúng thứ tự.

**Acceptance Scenarios**:

1. **Given** nhóm ảnh có bản chép cho nhiều ảnh, **When** người dùng sửa bản chép của một ảnh, **Then** nội dung các ảnh khác không thay đổi.
2. **Given** người dùng muốn sao chép kết quả, **When** người dùng sao chép một mục hoặc toàn bộ các mục đã có bản chép, **Then** văn bản được sao chép đúng với nội dung đang hiển thị và giữ thứ tự ảnh ban đầu.
3. **Given** người dùng tải TXT, **When** nhóm ảnh có các bản chép đã hoàn tất, **Then** tệp có một bản chép trên mỗi dòng theo thứ tự ảnh ban đầu và có các chỉnh sửa mới nhất.
4. **Given** một số ảnh vẫn lỗi hoặc đang xử lý, **When** người dùng sao chép toàn bộ hoặc tải TXT, **Then** thao tác sao chép chỉ lấy các bản chép đã hoàn tất theo đúng thứ tự ảnh; tệp TXT có một dòng cho mỗi ảnh theo thứ tự ban đầu, để trống dòng của ảnh chưa hoàn tất và thông báo ý nghĩa của các dòng trống.

---

### User Story 3 — Thử lại riêng ảnh bị lỗi (Priority: P1)

Khi nhận dạng một ảnh thất bại, người dùng muốn thử lại ảnh đó mà không mất kết quả hoặc chỉnh sửa ở những ảnh đã hoàn tất.

**Why this priority**: Một ảnh lỗi không nên buộc người dùng làm lại cả nhóm ảnh hoặc nhập lại các chỉnh sửa đã thực hiện.

**Independent Test**: Tạo nhóm ảnh có một mục lỗi và các mục thành công, sửa ít nhất một kết quả thành công, thử lại mục lỗi, rồi xác nhận chỉ mục đó được xử lý lại và bản sửa vẫn còn nguyên.

**Acceptance Scenarios**:

1. **Given** một ảnh trong nhóm ảnh bị lỗi, **When** người dùng xem mục đó, **Then** ứng dụng hiển thị trạng thái lỗi và thao tác thử lại dành riêng cho ảnh đó.
2. **Given** một mục lỗi cùng các mục đã hoàn tất, trong đó có bản chép đã được sửa, **When** người dùng thử lại mục lỗi, **Then** chỉ ảnh lỗi được nhận dạng lại và mọi bản chép đã hoàn tất hoặc đã sửa khác vẫn giữ nguyên.
3. **Given** lần thử lại tiếp tục thất bại, **When** ứng dụng cập nhật kết quả, **Then** lỗi vẫn được gắn với đúng ảnh đó và người dùng có thể thử lại lần nữa mà không ảnh hưởng các mục còn lại.

---

### Edge Cases

- Nhóm ảnh có định dạng JPG, JPEG và PNG trộn lẫn; mỗi ảnh vẫn được ghép với đúng bản xem trước và bản chép.
- Ảnh lớn hơn 25 MB bị từ chối với thông báo giới hạn dung lượng; việc này không ngăn các ảnh hợp lệ khác trong cùng lượt chọn được xử lý.
- Có nhiều ảnh trùng tên tệp; mỗi lần chọn vẫn là một mục riêng theo vị trí trong nhóm ảnh.
- Ảnh không được hỗ trợ, không đọc được hoặc không tạo ra bản chép nào được đánh dấu lỗi riêng; các ảnh hợp lệ khác vẫn tiếp tục.
- Khi nhóm ảnh có cả mục thành công, đang xử lý và thất bại, sao chép toàn bộ chỉ lấy bản chép đã hoàn tất; TXT giữ một dòng mỗi ảnh và để trống các dòng chưa hoàn tất.
- Tất cả ảnh đều thất bại; từng mục vẫn có trạng thái lỗi và thao tác thử lại, còn sao chép/tải kết quả được thông báo là chưa có văn bản.
- Người dùng thử lại một ảnh nhiều lần; kết quả hoặc lỗi mới chỉ cập nhật mục đó.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: Người dùng MUST có thể tải ảnh, xem kết quả, chỉnh sửa, sao chép và tải TXT mà không cần tạo tài khoản hoặc đăng nhập.
- **FR-002**: Ứng dụng MUST cho phép tải tối đa 10 ảnh JPG, JPEG hoặc PNG đã cắt sẵn, tối đa 25 MB mỗi ảnh, trong mỗi nhóm ảnh; mỗi ảnh được xem là chứa một dòng chữ viết tay tiếng Anh. Khi người dùng cố thêm ảnh vượt quá giới hạn 10 ảnh, ứng dụng MUST không đưa ảnh vượt giới hạn vào nhóm hiện tại và MUST thông báo để người dùng bắt đầu nhóm mới. Ảnh lớn hơn 25 MB MUST bị từ chối kèm thông báo giới hạn dung lượng; ảnh hợp lệ khác trong cùng lượt chọn MUST vẫn được xử lý.
- **FR-003**: Ứng dụng MUST giữ nguyên thứ tự các ảnh người dùng chọn và hiển thị một mục riêng cho mỗi ảnh, kể cả mục có lỗi.
- **FR-004**: Ứng dụng MUST hiển thị ảnh xem trước ngay khi ảnh được thêm vào nhóm; bản chép hoặc trạng thái xử lý/lỗi MUST xuất hiện cạnh đúng ảnh đó.
- **FR-005**: Người dùng MUST có thể sửa độc lập bản chép của từng ảnh; nội dung đã sửa MUST được giữ trong nhóm ảnh hiện tại khi người dùng thao tác với ảnh khác.
- **FR-006**: Người dùng MUST có thể sao chép bản chép của một ảnh hoặc sao chép các bản chép đã hoàn tất theo thứ tự ảnh ban đầu.
- **FR-007**: Người dùng MUST có thể tải TXT có một dòng cho mỗi ảnh theo thứ tự ảnh ban đầu. Tệp MUST dùng bản chép đã sửa mới nhất cho ảnh hoàn tất và để trống dòng tương ứng với ảnh đang xử lý hoặc bị lỗi.
- **FR-008**: Khi một ảnh thất bại, ứng dụng MUST chỉ rõ ảnh đó và cung cấp thao tác thử lại riêng cho ảnh đó.
- **FR-009**: Thử lại một ảnh MUST chỉ xử lý lại ảnh được chọn; kết quả, thứ tự và các chỉnh sửa của những ảnh khác MUST được giữ nguyên. Nếu thử lại thất bại, mục đó MUST tiếp tục hiển thị trạng thái lỗi và có thể thử lại.
- **FR-010**: Ảnh không được hỗ trợ hoặc không đọc được MUST có thông báo lỗi gắn với đúng mục; lỗi ở một ảnh MUST không ngăn các ảnh hợp lệ khác trong nhóm ảnh được xử lý.
- **FR-011**: Ứng dụng MUST hiển thị trạng thái xử lý riêng cho từng ảnh và MUST đưa bản chép hoặc lỗi ra ngay khi ảnh đó hoàn tất, không cần chờ toàn bộ nhóm ảnh.
- **FR-012**: Ứng dụng MUST không gửi ảnh ghi chú hoặc bản chép đến dịch vụ nhận dạng do bên thứ ba vận hành.
- **FR-013**: Ứng dụng MUST chỉ giữ ảnh và bản chép trong phiên trang hiện tại; khi người dùng tải lại hoặc rời trang, ứng dụng MUST xóa dữ liệu phiên và không cung cấp chức năng khôi phục.

### Key Entities *(include if feature involves data)*

- **Nhóm ảnh**: Tập hợp một hoặc nhiều ảnh do người dùng chọn, có thứ tự cố định trong lượt làm việc hiện tại.
- **Mục ảnh**: Một ảnh riêng lẻ cùng vị trí trong nhóm ảnh, bản xem trước và trạng thái nhận dạng.
- **Bản chép**: Văn bản nhận dạng gắn với một mục ảnh; có thể được người dùng chỉnh sửa, sao chép hoặc đưa vào TXT.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Với nhóm ảnh thử nghiệm gồm 10 ảnh JPG/PNG, 100% ảnh được hiển thị thành mục riêng theo đúng thứ tự chọn, có ảnh xem trước và bản chép hoặc thông báo lỗi tương ứng.
- **SC-002**: Với nhóm ảnh có 10 bản chép đã hoàn tất, nội dung sao chép và TXT khớp chính xác với các bản chép đang hiển thị, kể cả chỉnh sửa, và giữ đúng thứ tự ảnh.
- **SC-003**: Trong nhóm gồm 10 ảnh có một ảnh lỗi và ít nhất một bản chép đã sửa, thử lại ảnh lỗi không làm thay đổi bất kỳ bản chép đã hoàn tất nào; mọi chỉnh sửa trước đó vẫn còn nguyên.
- **SC-004**: Ít nhất 9 trong 10 người dùng lần đầu có thể tải năm ảnh, sửa một bản chép và sao chép hoặc tải TXT mà không cần trợ giúp trong vòng ba phút sau khi kết quả nhận dạng đã sẵn sàng.
- **SC-005**: Với nhóm 10 ảnh có 8 bản chép hoàn tất và 2 ảnh chưa hoàn tất, TXT có đúng 10 dòng theo thứ tự ảnh; hai dòng chưa hoàn tất để trống và tám dòng còn lại khớp với bản chép đang hiển thị, kể cả chỉnh sửa.
- **SC-006**: Trong nhóm thử nghiệm có ảnh hoàn tất ở các thời điểm khác nhau, bản chép hoặc lỗi của từng ảnh xuất hiện ngay khi ảnh đó hoàn tất, trước khi ảnh cuối cùng xử lý xong.
- **SC-007**: Không ảnh ghi chú hoặc bản chép nào trong quá trình nghiệm thu được gửi đến dịch vụ nhận dạng do bên thứ ba vận hành.
- **SC-008**: Sau khi tải lại hoặc rời trang, ảnh và bản chép của phiên trước không còn hiển thị hoặc có thể khôi phục.
- **SC-009**: Ảnh lớn hơn 25 MB bị từ chối và báo giới hạn dung lượng; ảnh hợp lệ được chọn cùng lượt vẫn được thêm và xử lý.

## Assumptions

- Người dùng cung cấp ảnh đã cắt theo dòng; phiên bản đầu không tự cắt trang nhiều dòng, không dịch hoặc biên tập lại nội dung.
- Giao diện và thông báo dùng tiếng Việt; nội dung cần nhận dạng là tiếng Anh.
- Mỗi lượt làm việc xử lý một nhóm ảnh có thứ tự; các ảnh trùng tên vẫn là những mục riêng biệt.
- Không đặt thời hạn tổng cho một nhóm ảnh; trạng thái được cập nhật theo từng ảnh và kết quả hiển thị khi ảnh đó hoàn tất.
- Ảnh và bản chép chỉ tồn tại trong phiên trang hiện tại; khi người dùng tải lại hoặc rời trang, ứng dụng xóa dữ liệu phiên và không cung cấp lịch sử hoặc chức năng khôi phục.
- Khi nhóm ảnh còn ảnh lỗi hoặc đang xử lý, sao chép toàn bộ chỉ lấy các bản chép đã hoàn tất; TXT vẫn có một dòng cho mỗi ảnh theo thứ tự ban đầu và để trống dòng tương ứng với ảnh chưa hoàn tất.
- Không đặt ngưỡng chính xác nhận dạng bằng số trong phiên bản này; nghiệm thu tập trung vào việc mỗi ảnh có bản chép để người dùng rà soát, chỉnh sửa hoặc có thông báo lỗi riêng.

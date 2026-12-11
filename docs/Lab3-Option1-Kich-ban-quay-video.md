# Kịch bản quay video Lab 3 — Option 1

Kịch bản đi theo 8 slide trong [PowerPoint Lab 3](Lab3-Option1-Ung-dung-OCR.pptx). Thời lượng dự kiến 8–10 phút, gồm cả thao tác demo. Phần in nghiêng là chỉ dẫn quay. Trước khi quay, điền mã nhóm, model dùng trong demo và số liệu so sánh thời gian ở slide 6. Chọn một ảnh trang viết tay tiếng Anh một cột và kiểm tra OCR.space cùng checkpoint đã sẵn sàng.

## Slide 1 — Số hóa ghi chú viết tay

*Hiện slide mở đầu. Chỉ vào ảnh chữ viết tay và bản chép bên dưới.*

> Em chào thầy. Nhóm em là [mã nhóm]. Trong Lab 3, nhóm em xây dựng ứng dụng nhận dạng chữ viết tay tiếng Anh để chuyển ảnh ghi chú thành văn bản có thể chỉnh sửa.
>
> Khi cần đưa một đoạn ghi chú viết tay vào tài liệu điện tử, sinh viên thường phải mở ảnh và gõ lại. Ứng dụng của nhóm tạo sẵn một bản chép để người dùng kiểm tra, sửa và sao chép vào tài liệu. Sau đây, nhóm em sẽ trình bày cách ứng dụng hoạt động và thử trực tiếp với ảnh thật.

## Slide 2 — Từ ảnh ghi chú sang tài liệu

*Lần lượt chỉ vào hai cột «Gõ tay» và «Dùng ứng dụng».*

> Nhóm em so sánh hai cách làm. Cách thứ nhất là đọc ảnh, gõ lại và đối chiếu với bản gốc. Cách thứ hai là tải ảnh lên ứng dụng, lấy kết quả nhận dạng rồi sửa những chỗ sai.
>
> Cả hai cách đều phải cho ra một bản chép đúng. Nhóm em muốn biết sau khi tính cả thời gian nhận dạng và sửa lỗi, dùng ứng dụng có giúp hoàn thành công việc nhanh hơn không.

## Slide 3 — Từ ảnh đến bản chép

*Chỉ lần lượt vào ba bước trên sơ đồ.*

> Mô hình của nhóm dựa trên nghiên cứu FAST của Wang và Du. Trong các biến thể M4, bộ trích xuất phong cách chữ viết, gọi tắt là SEN, cung cấp thông tin về cách viết. Mô hình dùng thông tin này cùng với đặc trưng từ ảnh để nhận dạng chuỗi ký tự.
>
> Phần nhóm em triển khai trong ứng dụng là quy trình chọn loại ảnh và mô hình, tách dòng khi cần, chạy nhận dạng và hiển thị bản chép. Người dùng có thể chỉnh sửa kết quả và sao chép sang tài liệu ngay sau khi kiểm tra.

## Slide 4 — Nhận dạng trên IAM và CVL

*Hiện bảng kết quả. Chỉ vào M4-local trên IAM rồi chuyển sang cột CVL.*

> Nhóm em huấn luyện trên IAM và chọn checkpoint theo CER trên tập validation trước khi đánh giá trên tập test. CER là tỷ lệ lỗi ở mức ký tự, còn WER là tỷ lệ lỗi ở mức từ. Hai chỉ số này càng thấp càng tốt.
>
> Trên 1.480 ảnh dòng của IAM test, M4-local đạt CER 5,32% và WER 18,36%, thấp nhất trong các mô hình trên bảng.
>
> Nhóm em cũng dùng trực tiếp các checkpoint đã huấn luyện trên IAM để đánh giá trên 10.980 ảnh dòng tiếng Anh của CVL, một bộ dữ liệu ngoài bài báo. Trên CVL, M3 có CER 17,29%, thấp hơn hai biến thể M4 trong bảng. Thứ tự theo CER thay đổi khi chuyển sang bộ dữ liệu này.

## Slide 5 — Demo trên ảnh thật

*Chuyển sang cửa sổ ứng dụng. Hiện ảnh nguyên trang có nhiều dòng chữ.*

> Mô hình nhận dạng của nhóm chỉ được huấn luyện trên ảnh chứa một dòng chữ. Vì vậy, khi người dùng tải lên ảnh có nhiều dòng, ứng dụng cần tách trang thành các ảnh một dòng trước khi nhận dạng. Nhóm em dùng OCR.space để xác định vị trí từng dòng và cắt ảnh theo các vùng đó.

*Chọn **Ảnh nguyên trang** và **OCR.space**, tải ảnh lên rồi bấm **Hoàn tất**. Mở mục **Ảnh cắt theo dòng** để cho thấy các vùng đã tách.*

> Đây là các ảnh dòng sau khi tách, được hiển thị theo thứ tự đọc. Bây giờ em chọn mô hình [tên model dùng khi quay] và bấm **Nhận dạng**. Mô hình đọc từng ảnh dòng. Sau đó, ứng dụng ghép kết quả theo thứ tự để tạo bản chép của cả trang.

*Đối chiếu kết quả thật với ảnh gốc. Nếu có lỗi, sửa trực tiếp trong ô văn bản. Bấm **Sao chép** rồi dán vào tài liệu đang mở.*

> Em kiểm tra lại bản chép với ảnh gốc. [Nếu có lỗi, chỉ vào từ đó và nói từ đúng rồi sửa trên màn hình.] Sau khi kiểm tra xong, em bấm **Sao chép** và dán toàn bộ bản chép vào tài liệu.

## Slide 6 — So sánh thời gian hoàn thành

*Hiện bảng đã điền số đo. Dùng kết quả của đúng loại ảnh mà nhóm đã thử.*

> Nhóm em dùng cùng [số ảnh] cho hai quy trình. Với mỗi ảnh, nhóm bắt đầu đo khi mở ảnh và dừng khi đã có bản chép được kiểm tra. Thời gian dùng ứng dụng tính cả lúc tải ảnh, tách dòng nếu dùng ảnh nguyên trang, chạy nhận dạng, rà soát và sửa lỗi.
>
> Khi gõ tay, thời gian trung vị là [A] giây mỗi ảnh. Khi dùng ứng dụng, thời gian trung vị là [B] giây mỗi ảnh. Trên bộ ảnh đã thử, dùng ứng dụng [nhanh hơn hoặc chậm hơn C giây mỗi ảnh, hoặc cho thời gian tương đương].

## Slide 7 — Mô hình phù hợp nhất với ảnh một dòng

*Chỉ vào ảnh gốc, phiên âm và dự đoán M4-local trên slide.*

> Ảnh một dòng được cắt rõ là đầu vào phù hợp nhất với mô hình vì đó là dạng ảnh dùng để huấn luyện. Với ảnh nguyên trang, kết quả còn phụ thuộc vào bước tách dòng. Ví dụ, nếu vùng cắt làm mất chữ ở đầu dòng hoặc gộp hai dòng, mô hình sẽ khó đọc đúng nội dung.
>
> Ngay cả với ảnh một dòng, ứng dụng vẫn có thể nhận nhầm từ. Trong ví dụ trên slide, từ *mesa* được đọc thành *maa*. Vì vậy, người dùng vẫn cần đối chiếu với ảnh gốc trước khi dùng bản chép.

## Slide 8 — Kết luận

> Ứng dụng của nhóm chuyển ảnh chữ viết tay tiếng Anh thành bản chép để người dùng kiểm tra, chỉnh sửa và đưa vào tài liệu. Nhóm đã đánh giá mô hình trên IAM và CVL, đồng thời demo quy trình tách dòng và nhận dạng trên một ảnh nguyên trang.
>
> Với [loại ảnh và số mẫu đã thử], phép đo cho thấy [kết luận ngắn theo kết quả slide 6]. Hướng tiếp theo của nhóm là cải thiện bước tách dòng để xử lý ảnh nguyên trang ổn định hơn.
>
> Em cảm ơn thầy đã theo dõi.

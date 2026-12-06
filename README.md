# OCR chữ viết tay

Ứng dụng của Intro2ML Lab 3 nhận dạng chữ viết tay tiếng Anh từ ảnh JPG hoặc PNG đã cắt theo từng dòng. Mỗi nhóm có tối đa 10 ảnh, 25 MB mỗi ảnh. Bạn có thể sửa và sao chép từng bản chép, sao chép toàn bộ theo thứ tự đã chọn hoặc thử lại riêng ảnh lỗi. Ảnh và bản chép chỉ tồn tại trong phiên trang hiện tại. Mô hình chạy cục bộ, không cần tài khoản.

Giao diện React/Vite/TypeScript được chuyển từ `Intro2ML-CourseProject`. FastAPI phục vụ bản build của giao diện và nhận từng ảnh tại `POST /api/transcriptions`. Khi app đang chạy, có thể xem tài liệu API tại `/docs`.

Thanh đầu trang cho phép chọn tiếng Việt hoặc tiếng Anh và giao diện sáng hoặc tối. Trình duyệt lưu hai tùy chọn này cho lần mở sau. Khi bắt đầu nhóm mới, ứng dụng yêu cầu xác nhận trước khi xóa nhóm hiện tại.

Chọn ảnh và bấm vào ảnh trong panel để xem lớn. Dùng nút **×** trên từng ảnh để bỏ ảnh đó trước khi nhấn **Hoàn tất**. Nếu chọn vượt giới hạn 10 ảnh, app báo số ảnh bị bỏ qua. Mỗi trang OCR hiển thị một ảnh và bản chép hoặc trạng thái của ảnh đó.

Nút **Sao chép** nằm trong ô văn bản. **Sao chép toàn bộ** giữ thứ tự ảnh, mỗi trang một dòng, và để trống dòng chưa có nội dung. Khi chưa có mô hình khả dụng, các trang gặp lỗi thiếu mô hình có văn bản mẫu có thể sửa. Nếu chưa có bản chép OCR nào, nút **Sao chép toàn bộ** dùng các đoạn mẫu để demo. Các nút hiển thị **Đã sao chép** sau khi lưu thành công vào clipboard.

## Chạy trên máy

Cần Python 3.12+, uv và Node.js. Từ thư mục gốc của repo, chạy trong PowerShell:

```powershell
uv sync --extra ocr
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
$env:LAB3_HTR_CHECKPOINT = 'D:\models\best.pt'
uv run --extra ocr lab3
```

Mở [http://127.0.0.1:8000](http://127.0.0.1:8000). Dùng `best.pt` từ lần huấn luyện OCR thật bằng [train-ocr.ipynb](notebook/train-ocr.ipynb), được chọn theo CER trên tập validation. Ứng dụng đọc metadata của checkpoint để dựng đúng cấu hình HAM/visual context và nạp trọng số trên CPU. Checkpoint không có sẵn trong repo. Nếu chỉ cần mở giao diện và kiểm tra lỗi thiếu mô hình, bỏ `--extra ocr` khỏi hai lệnh uv và bỏ dòng cấu hình checkpoint.

Khi phát triển giao diện, chạy `npm.cmd --prefix frontend run dev` ở terminal khác rồi mở địa chỉ Vite in ra. Vite chuyển tiếp các yêu cầu API đến FastAPI ở cổng 8000.

## Kiểm tra

```powershell
uv run pytest
npm.cmd --prefix frontend run typecheck
npm.cmd --prefix frontend run build
```

Test API dùng bộ nhận dạng giả để kiểm tra luồng gửi ảnh và xử lý lỗi.

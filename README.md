# OCR chữ viết tay

Ứng dụng của Intro2ML Lab 3 nhận dạng chữ viết tay tiếng Anh từ ảnh JPG hoặc PNG đã cắt theo từng dòng. Mỗi nhóm có tối đa 10 ảnh, 25 MB mỗi ảnh. Bạn có thể sửa và sao chép từng bản chép, sao chép toàn bộ theo thứ tự đã chọn hoặc bấm **Thử lại ảnh này** bên dưới nội dung để nhận dạng lại ảnh đang xem. Ảnh và bản chép chỉ tồn tại trong phiên trang hiện tại. Mô hình chạy cục bộ, không cần tài khoản.

Giao diện React/Vite/TypeScript được chuyển từ `Intro2ML-CourseProject`. FastAPI phục vụ bản build của giao diện và nhận từng ảnh tại `POST /api/transcriptions`. Khi app đang chạy, có thể xem tài liệu API tại `/docs`.

Thanh đầu trang cho phép chọn tiếng Việt hoặc tiếng Anh và giao diện sáng hoặc tối. Trình duyệt lưu hai tùy chọn này cho lần mở sau. Khi bắt đầu nhóm mới, ứng dụng yêu cầu xác nhận trước khi xóa nhóm hiện tại.

Chọn ảnh và bấm vào ảnh trong panel để xem lớn. Dùng nút **×** trên từng ảnh để bỏ ảnh đó trước khi nhấn **Hoàn tất**. Nếu chọn vượt giới hạn 10 ảnh, app báo số ảnh bị bỏ qua. Mỗi trang OCR hiển thị một ảnh và bản chép hoặc trạng thái của ảnh đó.

Nút **Sao chép** nằm trong ô văn bản. **Sao chép toàn bộ** giữ thứ tự ảnh, mỗi trang một dòng, và để trống dòng chưa có nội dung. Khi chưa có mô hình khả dụng, các trang gặp lỗi thiếu mô hình có văn bản mẫu có thể sửa. Nếu chưa có bản chép OCR nào, nút **Sao chép toàn bộ** dùng các đoạn mẫu để demo. Các nút hiển thị **Đã sao chép** sau khi lưu thành công vào clipboard.

## Chạy web app trên Windows

Nếu app đang chạy, mở [web app tại cổng 8001](http://127.0.0.1:8001) và chuyển đến bước 4.

### 1. Chuẩn bị lần đầu

Bạn cần Python 3.12+, `uv` và Node.js. Mở PowerShell trong thư mục `Intro2ML-Lab3` có file `pyproject.toml`. Nếu đang ở thư mục cha `lab3`, chạy `cd .\Intro2ML-Lab3`.

Chạy ba lệnh dưới đây một lần để cài thư viện và build giao diện.

```powershell
uv sync --locked --extra ocr
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
```

### 2. Đặt checkpoint vào đúng thư mục

Giải nén gói Kaggle vào `checkpoints/` trong thư mục dự án và giữ nguyên cấu trúc dưới đây. Chỉ cần đặt các file của model bạn muốn dùng. Nếu tải Kaggle bị `403`, đăng nhập bằng tài khoản có quyền hoặc lấy file trực tiếp từ nhóm. [Checkpoint của nhóm trên Kaggle](https://www.kaggle.com/datasets/nvtd1796/iam-fast-fwa-checkpoints)

| Model | Đường dẫn từ thư mục dự án | Mã dùng trong API |
| --- | --- | --- |
| M1 | `checkpoints/M1/best.pt` | `m1` |
| M2 | `checkpoints/M2/best.pt` | `m2` |
| M3 | `checkpoints/M3/best.pt` | `m3` |
| M4 Global | `checkpoints/M4/global/best.pt` | `m4-global` |
| M4 Local | `checkpoints/M4/local/best.pt` | `m4-local` |

### 3. Khởi động app

Chạy lệnh sau từ thư mục `Intro2ML-Lab3`.

```powershell
uv run --extra ocr uvicorn lab3.app:app --host 127.0.0.1 --port 8001
```

Khi PowerShell báo `Uvicorn running`, mở [web app tại cổng 8001](http://127.0.0.1:8001). Giữ PowerShell mở trong lúc dùng app. Bấm `Ctrl+C` để dừng server.

### 4. Chọn model và nhận dạng ảnh

1. Chọn model ở mục **Model OCR** đầu trang. App tự tìm file ở các đường dẫn trong bảng và chọn M3 nếu có file M3 và chưa đặt model mặc định riêng.
2. Tải ảnh JPG hoặc PNG chứa **một dòng chữ viết tay tiếng Anh**, rồi bấm **Hoàn tất**. Nếu ảnh có nhiều dòng, cắt thành từng ảnh trước khi tải lên.
3. Để so sánh trên cùng một ảnh, chọn model khác rồi bấm **Thử lại ảnh này**. Xem tên model đã tạo ra kết quả ngay dưới bản chép.

### Đặt model mặc định hoặc dùng checkpoint ở vị trí khác

Trước khi khởi động app ở bước 3, có thể trỏ `LAB3_HTR_CHECKPOINT` đến file muốn chọn mặc định. Ví dụ, chọn M4 Local mặc định bằng lệnh sau.

```powershell
$env:LAB3_HTR_CHECKPOINT = (Resolve-Path -LiteralPath '.\checkpoints\M4\local\best.pt' -ErrorAction Stop).Path
```

Đường dẫn riêng đến bundle OCR hoặc FWA từ notebook sẽ xuất hiện dưới tên **Checkpoint cấu hình sẵn**. [Notebook train-senocr](notebook/train-senocr.ipynb)

### Kiểm tra nhận dạng qua API

Mở một cửa sổ PowerShell khác. Thay đường dẫn ảnh và mã model theo bảng ở bước 2.

```powershell
curl.exe -sS -w '\nHTTP %{http_code}\n' -F 'file=@D:\images\line.png' 'http://127.0.0.1:8001/api/transcriptions?model=m3'
```

`HTTP 200` kèm trường `transcript` xác nhận model đã trả bản chép. Với `HTTP 503` và `model_unavailable`, kiểm tra mã model và vị trí checkpoint. Xem danh sách model mà app tìm thấy qua [API danh sách model](http://127.0.0.1:8001/api/models).

### Chạy demo hoặc phát triển giao diện

- **Demo giao diện khi chưa có checkpoint.** Chạy bước 1 và bước 3. Khi tải ảnh, app hiển thị văn bản mẫu để thử chỉnh sửa và sao chép.
- **Phát triển giao diện.** Giữ backend chạy ở cổng 8001. Trong cửa sổ PowerShell khác, đặt `$env:VITE_API_TARGET = 'http://127.0.0.1:8001'` rồi chạy `npm.cmd --prefix frontend run dev`. Mở địa chỉ Vite in ra.

## Kiểm tra

```powershell
uv run --extra ocr pytest
npm.cmd --prefix frontend run typecheck
npm.cmd --prefix frontend run build
```

Các test checkpoint tạo trọng số kiểm thử từ định nghĩa model trong notebook, đối chiếu kết quả suy luận và gửi ảnh qua API. Các test này chạy cục bộ với `--extra ocr`.

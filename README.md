# OCR chữ viết tay

Ứng dụng của Intro2ML Lab 3 nhận dạng chữ viết tay tiếng Anh từ ảnh JPG hoặc PNG đã cắt theo từng dòng. Mỗi nhóm có tối đa 10 ảnh, 25 MB mỗi ảnh. Bạn có thể sửa và sao chép từng bản chép, sao chép toàn bộ theo thứ tự đã chọn hoặc thử lại riêng ảnh lỗi. Ảnh và bản chép chỉ tồn tại trong phiên trang hiện tại. Mô hình chạy cục bộ, không cần tài khoản.

Giao diện React/Vite/TypeScript được chuyển từ `Intro2ML-CourseProject`. FastAPI phục vụ bản build của giao diện và nhận từng ảnh tại `POST /api/transcriptions`. Khi app đang chạy, có thể xem tài liệu API tại `/docs`.

Thanh đầu trang cho phép chọn tiếng Việt hoặc tiếng Anh và giao diện sáng hoặc tối. Trình duyệt lưu hai tùy chọn này cho lần mở sau. Khi bắt đầu nhóm mới, ứng dụng yêu cầu xác nhận trước khi xóa nhóm hiện tại.

Chọn ảnh và bấm vào ảnh trong panel để xem lớn. Dùng nút **×** trên từng ảnh để bỏ ảnh đó trước khi nhấn **Hoàn tất**. Nếu chọn vượt giới hạn 10 ảnh, app báo số ảnh bị bỏ qua. Mỗi trang OCR hiển thị một ảnh và bản chép hoặc trạng thái của ảnh đó.

Nút **Sao chép** nằm trong ô văn bản. **Sao chép toàn bộ** giữ thứ tự ảnh, mỗi trang một dòng, và để trống dòng chưa có nội dung. Khi chưa có mô hình khả dụng, các trang gặp lỗi thiếu mô hình có văn bản mẫu có thể sửa. Nếu chưa có bản chép OCR nào, nút **Sao chép toàn bộ** dùng các đoạn mẫu để demo. Các nút hiển thị **Đã sao chép** sau khi lưu thành công vào clipboard.

## Chạy web app với checkpoint trên Windows

Cần Python 3.12+, `uv` và Node.js (ví dụ Node.js 22). Mở PowerShell tại thư mục `Intro2ML-Lab3` chứa `pyproject.toml` và `frontend/`.

Nếu PowerShell đang mở ở thư mục cha `lab3`, chạy `Set-Location .\Intro2ML-Lab3` trước.

### 1. Chuẩn bị checkpoint

Checkpoint được cung cấp riêng. Tạo thư mục lưu checkpoint trong repo trước.

```powershell
New-Item -ItemType Directory -Path '.\checkpoints' -Force
```

Giải nén file tải về từ Kaggle hoặc lấy `best.pt` trực tiếp từ nhóm model. Chọn checkpoint của một lần huấn luyện thật theo bảng dưới, rồi chép file đã chọn vào `checkpoints\best.pt`. Nếu Kaggle báo `403`, cần mở link bằng tài khoản đã được cấp quyền hoặc lấy file trực tiếp từ nhóm. [Checkpoint của nhóm trên Kaggle](https://www.kaggle.com/datasets/nvtd1796/iam-fast-fwa-checkpoints)

| Muốn chạy | File cần chọn |
| --- | --- |
| FWA có SEN và Bridge | `train/fwa/best.pt` từ [train-senocr.ipynb](notebook/train-senocr.ipynb) |
| OCR HAM + Vis | `train/ocr/best.pt` từ [train-senocr.ipynb](notebook/train-senocr.ipynb) |
| OCR M1, M2 hoặc M3 | `train/ocr/<VARIANT>/best.pt` từ [train-ocr.ipynb](notebook/train-ocr.ipynb), với `<VARIANT>` là `M1`, `M2` hoặc `M3` |

Bundle `train/fwa/best.pt` đã chứa recognizer, SEN, Bridge và metadata. App nhận trực tiếp bundle này. Thư mục `checkpoints/` được Git bỏ qua.

### 2. Cài đặt và khởi động

```powershell
uv sync --locked --extra ocr
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
```

Trong cùng cửa sổ PowerShell, chạy `Test-Path -LiteralPath '.\checkpoints\best.pt' -PathType Leaf`. Khi kết quả là `True`, cấu hình checkpoint rồi chạy server. Nếu lưu file ngoài repo, thay `.\checkpoints\best.pt` bằng đường dẫn thực tế. Nếu chưa có file, dùng lệnh ở mục **Chạy demo hoặc phát triển giao diện**.

```powershell
$env:LAB3_HTR_CHECKPOINT = (Resolve-Path -LiteralPath '.\checkpoints\best.pt' -ErrorAction Stop).Path
uv run --extra ocr lab3
```

App phục vụ web tại `127.0.0.1:8000` và nạp model lên CPU khi nhận ảnh đầu tiên. Khi đổi checkpoint, dừng server bằng `Ctrl+C`, cập nhật biến môi trường rồi chạy lại lệnh khởi động.

### 3. Kiểm tra nhận dạng

Mở web app, chọn ảnh JPG hoặc PNG đã cắt theo một dòng chữ viết tay tiếng Anh, rồi bấm **Hoàn tất**. [Mở web app](http://127.0.0.1:8000)

Để kiểm tra trực tiếp API, mở một cửa sổ PowerShell khác và thay `D:\images\line.png` bằng đường dẫn đến ảnh của bạn.

```powershell
curl.exe -sS -w '\nHTTP %{http_code}\n' -F 'file=@D:\images\line.png' http://127.0.0.1:8000/api/transcriptions
```

`HTTP 200` kèm trường `transcript` xác nhận đã nhận dạng bằng model. Nếu nhận `HTTP 503` với `model_unavailable`, kiểm tra `LAB3_HTR_CHECKPOINT` trong cửa sổ chạy server và đối chiếu file với bảng trên. Trang web có thể hiển thị văn bản mẫu khi model chưa khả dụng.

### Chạy demo hoặc phát triển giao diện

- **Demo giao diện.** Build frontend theo bước 2, chạy `Remove-Item Env:LAB3_HTR_CHECKPOINT -ErrorAction SilentlyContinue` rồi `uv run lab3` để mở app với văn bản mẫu.
- **Phát triển giao diện.** Sau khi chạy `npm.cmd --prefix frontend ci`, giữ backend chạy ở cổng 8000 và chạy `npm.cmd --prefix frontend run dev` ở cửa sổ khác. Mở địa chỉ Vite in ra để xem thay đổi trên giao diện.

## Kiểm tra

```powershell
uv run --extra ocr pytest
npm.cmd --prefix frontend run typecheck
npm.cmd --prefix frontend run build
```

Các test checkpoint tạo trọng số kiểm thử từ định nghĩa model trong notebook, đối chiếu kết quả suy luận và gửi ảnh qua API. Các test này chạy cục bộ với `--extra ocr`.

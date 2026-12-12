# OCR chữ viết tay

Chạy các lệnh trong tài liệu này từ thư mục `Application/`.

Ứng dụng của Intro2ML Lab 3 nhận dạng chữ viết tay tiếng Anh từ ảnh JPG hoặc PNG. Chọn **Ảnh một dòng** (mặc định) cho ảnh đã cắt hoặc **Ảnh nguyên trang** cho một trang một cột. Mỗi nhóm dùng cùng một loại ảnh và nhận tối đa 10 ảnh, 25 MB mỗi ảnh. Ứng dụng giữ ảnh và bản chép trong bộ nhớ của phiên trang hiện tại. Các model nhận dạng chạy cục bộ.

Giao diện React/Vite/TypeScript được chuyển từ `Intro2ML-CourseProject`. FastAPI phục vụ bản build của giao diện và nhận ảnh một dòng tại `POST /api/transcriptions`. Ảnh nguyên trang dùng hai endpoint riêng để tách dòng và nhận dạng. Khi app đang chạy, có thể xem tài liệu API tại `/docs`.

Thanh đầu trang cho phép chọn tiếng Việt hoặc tiếng Anh và giao diện sáng hoặc tối. Trình duyệt lưu hai tùy chọn này cho lần mở sau. Khi bắt đầu nhóm mới, ứng dụng yêu cầu xác nhận trước khi xóa nhóm hiện tại.

Chọn ảnh và bấm vào ảnh trong panel để xem lớn. Dùng nút **×** trên từng ảnh để bỏ ảnh đó trước khi nhấn **Hoàn tất**. Nếu chọn vượt giới hạn 10 ảnh, app báo số ảnh bị bỏ qua. Mỗi trang OCR hiển thị một ảnh và bản chép hoặc trạng thái của ảnh đó.

Nút **Sao chép** nằm trong ô bản chép có thể chỉnh sửa. **Sao chép toàn bộ** giữ thứ tự ảnh và các dấu xuống dòng trong từng bản chép, chèn một dấu xuống dòng giữa hai ảnh và để trống vị trí ảnh chưa có nội dung. Ở chế độ **Ảnh một dòng**, khi chưa có mô hình khả dụng, ứng dụng hiển thị văn bản mẫu có thể sửa để thử sao chép.

## Chạy web app trên Windows

Nếu app đã chạy với phiên bản bạn muốn dùng, mở [web app tại cổng 8001](http://127.0.0.1:8001) và chuyển đến bước 4.

### 1. Chuẩn bị lần đầu

Bạn cần Python 3.12+, `uv` và Node.js. Mở PowerShell trong thư mục `Application/` của repo, nơi chứa `pyproject.toml` của demo.

Khi thiết lập lần đầu, chạy các lệnh sau để cài thư viện và tạo bản build giao diện trong `frontend/dist`. FastAPI phục vụ giao diện từ thư mục này.

```powershell
uv sync --locked --extra ocr
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
```

Khi cập nhật mã nguồn, chạy lệnh tương ứng với phần thay đổi.

| Thay đổi | Việc cần làm |
| --- | --- |
| Mã giao diện trong `frontend/` hoặc thiếu `frontend/dist/index.html` | Chạy `npm.cmd --prefix frontend run build` từ thư mục dự án, rồi tải lại trang ở cổng 8001. |
| Thư viện Node trong `frontend/package-lock.json` | Chạy `npm.cmd --prefix frontend ci` rồi build giao diện. |
| Thư viện Python trong `uv.lock` | Chạy `uv sync --locked --extra ocr` rồi khởi động lại backend. |
| Mã Python, ví dụ xử lý tách dòng, hoặc cấu hình trong `.env` | Dừng backend bằng `Ctrl+C` rồi khởi động lại theo bước 3. Có thể dùng lại bản build giao diện hiện tại. |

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

Chạy từ thư mục `Application/`. Nếu đã điền khóa OCR.space hoặc Azure vào `.env`, dùng lệnh có `--env-file`.

```powershell
uv run --env-file .env --extra ocr uvicorn lab3.app:app --host 127.0.0.1 --port 8001
```

Khi chưa có `.env`, dùng lệnh sau. Ảnh nguyên trang vẫn dùng được với bộ tách dòng đếm pixel.

```powershell
uv run --extra ocr uvicorn lab3.app:app --host 127.0.0.1 --port 8001
```

Khi PowerShell báo `Uvicorn running`, mở [web app tại cổng 8001](http://127.0.0.1:8001). Giữ PowerShell mở trong lúc dùng app. Bấm `Ctrl+C` để dừng server.

### 4. Chọn model và nhận dạng ảnh

1. Với **Ảnh một dòng**, tải JPG hoặc PNG, chọn model rồi bấm **Hoàn tất**. Bấm **Thử lại ảnh này** để nhận dạng lại ảnh đang xem. App chọn M3 mặc định nếu có checkpoint M3 và chưa đặt model mặc định riêng.
2. Với **Ảnh nguyên trang**, tải ảnh một cột có dòng tương đối tách biệt, chọn **Đếm pixel tối theo hàng** hoặc một bộ tách đã cấu hình (**Kraken**, **OCR.space**, **Azure Document Intelligence**) rồi bấm **Hoàn tất**. Xem trước từng vùng ở mục **Ảnh cắt theo dòng**.
3. Chọn **Model OCR** trước hoặc sau khi tách dòng, rồi bấm **Nhận dạng**, **Nhận dạng lại** hoặc **Nhận dạng tất cả**. Ba thao tác đều dùng lại ảnh đã cắt trong bộ nhớ backend. Bấm **Tách lại dòng** để gọi lại nhà cung cấp đang chọn, kể cả sau khi trang đã được nhận dạng.
4. Sửa hoặc sao chép bản chép ngay trong ô văn bản. Dòng nhận dạng thất bại có dấu `[Dòng n: không nhận dạng được]`. Khi lần nhận dạng thất bại hoàn toàn, ứng dụng giữ bản chép và chỉnh sửa cũ. Sau khi tách lại, bản chép cũ vẫn xuất hiện kèm nhãn cho biết nó dùng các vùng cắt trước.

### Đặt model mặc định hoặc dùng checkpoint ở vị trí khác

Trước khi khởi động app ở bước 3, có thể trỏ `LAB3_HTR_CHECKPOINT` đến file muốn chọn mặc định. Ví dụ, chọn M4 Local mặc định bằng lệnh sau.

```powershell
$env:LAB3_HTR_CHECKPOINT = (Resolve-Path -LiteralPath '.\checkpoints\M4\local\best.pt' -ErrorAction Stop).Path
```

Đường dẫn riêng đến bundle OCR hoặc FWA từ notebook sẽ xuất hiện dưới tên **Checkpoint cấu hình sẵn**. [Notebook train-senocr](../notebook/HETR/archive/train-senocr.ipynb)

### Kiểm tra nhận dạng qua API

Mở một cửa sổ PowerShell khác. Thay đường dẫn ảnh và mã model theo bảng ở bước 2.

```powershell
curl.exe -sS -w '\nHTTP %{http_code}\n' -F 'file=@D:\images\line.png' 'http://127.0.0.1:8001/api/transcriptions?model=m3'
curl.exe -sS -w '\nHTTP %{http_code}\n' -F 'file=@D:\images\page.jpg' 'http://127.0.0.1:8001/api/page-transcriptions?model=m3&segmenter=ocr-space'
```

API ảnh một dòng trả trường `transcript` khi nhận dạng thành công. API ảnh nguyên trang trả `lines` theo thứ tự đọc. Mỗi mục có `number` bắt đầu từ 1, `box` theo dạng `[trái, trên, phải, dưới]` tính bằng pixel trên ảnh gốc trước khi căn nghiêng hoặc áp dụng hướng EXIF, và `transcript` hoặc `error` (`empty_transcript` hay `inference_failed`). Cạnh phải và dưới là mốc ngoài vùng cắt. Với ảnh nghiêng, `box` bao vùng cắt đã chiếu về ảnh gốc. Khi không phát hiện dòng nào, API trả `HTTP 422` với mã `no_lines`.

Thêm `include_crops=true` vào truy vấn của API ảnh nguyên trang để nhận thêm `crop_preview` dưới dạng JPEG data URL khi có ảnh cắt. Bản xem trước được thu nhỏ để tải nhanh, còn model nhận vùng cắt ở độ phân giải gốc.

Giao diện dùng API hai bước dưới đây. Endpoint gộp `POST /api/page-transcriptions` vẫn có thể dùng cho client cần chạy cả hai bước trong một yêu cầu.

Cả hai endpoint nhận ảnh nguyên trang đều yêu cầu tham số `segmenter` với một trong các giá trị `projection`, `kraken`, `ocr-space` hoặc `azure`.

| Yêu cầu | Kết quả |
| --- | --- |
| `POST /api/page-segmentations?segmenter=projection` với multipart `file` | Trả `id` và danh sách vùng cắt kèm ảnh xem trước. |
| `POST /api/page-segmentations/{id}/transcriptions?model=m3` | Chạy OCR cục bộ trên chính ảnh cắt đã lưu và trả bản chép từng dòng. Có thể gửi lại với model khác. |
| `DELETE /api/page-segmentations/{id}` | Giải phóng các ảnh cắt trong backend. |

Backend giữ ảnh cắt ở độ phân giải gốc trong RAM tối đa 30 phút. Ảnh cắt có thể được giải phóng sớm khi bắt đầu nhóm mới, khi backend khởi động lại hoặc khi đầy bộ nhớ đệm. API trả `410 segmentation_expired` nếu cần tách lại. Quá trình nhận dạng không tự gọi lại nhà cung cấp tách dòng.

Với `HTTP 503` và `model_unavailable`, kiểm tra mã model và vị trí checkpoint. Danh sách checkpoint khả dụng và model mặc định cho ảnh nguyên trang có tại [API danh sách model](http://127.0.0.1:8001/api/models).

### Bật tách dòng bằng Azure

Khi OCR.space có cấu hình, giao diện chọn OCR.space ban đầu. Để dùng Azure, tạo tài nguyên Azure Document Intelligence. Trong thư mục dự án, tạo `.env` từ file mẫu nếu chưa có.

```powershell
if (-not (Test-Path -LiteralPath '.env')) { Copy-Item -LiteralPath '.env.example' -Destination '.env' }
```

Điền endpoint và API key vào `.env`. Lấy cả hai giá trị từ **Keys and Endpoint** của cùng một tài nguyên Azure. Git bỏ qua `.env`.

```dotenv
AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT=https://your-resource.cognitiveservices.azure.com
AZURE_DOCUMENT_INTELLIGENCE_KEY=your-key
```

Chạy FastAPI với `--env-file` để đọc cấu hình. Nếu server đang chạy, dừng bằng `Ctrl+C` rồi chạy lại lệnh này.

```powershell
uv run --env-file .env --extra ocr uvicorn lab3.app:app --host 127.0.0.1 --port 8001
```

Sau khi khởi động lại backend, chọn **Azure Document Intelligence** ở mục **Bộ tách dòng**. FastAPI gửi một bản JPEG dưới 4 MB đến Azure Read, quy đổi đa giác Azure về ảnh gốc và cắt theo hình chữ nhật bao đa giác. Model Lab 3 đã chọn tạo bản chép từ các vùng cắt ở độ phân giải gốc. Nếu Azure lỗi hoặc hết hạn mức, có thể chọn OCR.space nếu đã cấu hình rồi bấm **Tách lại dòng**.

```powershell
curl.exe -sS -w '\nHTTP %{http_code}\n' -F 'file=@D:\images\page.jpg' 'http://127.0.0.1:8001/api/page-transcriptions?model=m3&segmenter=azure'
```

`GET /api/page-segmenters` liệt kê các bộ tách dòng đã cấu hình. Khóa Azure được giữ phía FastAPI. Ảnh và bản chép trong giao diện vẫn thuộc phiên trang hiện tại. Thông tin giới hạn của Azure có trong [tài liệu gói F0](https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/service-limits?view=doc-intel-4.0.0).

Microsoft nêu rằng Azure lưu tạm ảnh được gửi và kết quả phân tích trong 24 giờ sau khi tác vụ hoàn tất. [Chính sách dữ liệu Azure Document Intelligence](https://learn.microsoft.com/en-us/azure/foundry/responsible-ai/document-intelligence/data-privacy-security)

### Bật tách dòng bằng OCR.space

Đăng ký API key miễn phí rồi thêm dòng sau vào `.env`. Có thể cấu hình OCR.space và Azure cùng lúc. [Đăng ký key OCR.space](https://ocr.space/ocrapi/freekey)

```dotenv
OCR_SPACE_API_KEY=your-ocr-space-key
```

Khởi động lại backend bằng `uv run --env-file .env --extra ocr uvicorn lab3.app:app --host 127.0.0.1 --port 8001`. Chọn **Ảnh nguyên trang → Bộ tách dòng → OCR.space**, hoặc gọi API trực tiếp.

```powershell
curl.exe -sS -w '\nHTTP %{http_code}\n' -F 'file=@D:\images\page.jpg' 'http://127.0.0.1:8001/api/page-transcriptions?model=m3&segmenter=ocr-space'
```

Backend chuẩn hóa hướng ảnh, tự căn nghiêng nhẹ bản xem trước rồi gửi bản JPEG dưới 1 MB đến **OCR.space Engine 2**. Backend lấy hình chữ nhật bao các khung từ của từng dòng và quy tọa độ về ảnh gốc để cắt. Mô hình Lab 3 đã chọn tạo bản chép từ các ảnh dòng này. Tọa độ trên trang chữ viết tay có thể thiếu nét hoặc gộp dòng. Nếu OCR.space gặp lỗi hoặc hết lượt, bạn có thể chọn bộ tách khác và bấm **Tách lại dòng**. [Tài liệu OCR.space](https://ocr.space/ocrapi)

Khi OCR.space hoặc Azure trả các khung chồng lấn cùng cột, backend tìm một ranh giới ngang ít nét mực để tách hai khung. Ảnh cắt có mép thẳng. Với ảnh nghiêng, OCR.space có thể áp dụng góc căn của bản xem trước khi cắt ở độ phân giải gốc. Với nét chạm giữa hai dòng, ảnh cắt vẫn có thể dính một phần nét hoặc mất nét sát mép. Ảnh cắt được lưu để dùng lại khi đổi model.

### Tách dòng cục bộ

- **Đếm pixel tối theo hàng** có sẵn khi chạy app. Backend ước lượng ngưỡng mực, căn nghiêng nhẹ và tìm những khoảng có ít pixel tối giữa các dòng. Cách này phù hợp nhất với ảnh một cột có dòng tương đối ngang.
- **Kraken** phát hiện đa giác của từng dòng bằng mô hình tách dòng đi kèm. Backend tô trắng bên ngoài đa giác để hạn chế nét của dòng lân cận. Checkpoint Lab 3 đã chọn nhận dạng các ảnh cắt. [Tài liệu Kraken 7.3](https://kraken.re/7.3/user_guide/inference.html)

Để bật Kraken, cài CLI và đưa `kraken` vào `PATH`, hoặc đặt `LAB3_KRAKEN_COMMAND` thành đường dẫn đến chương trình. Ví dụ cài vào một môi trường Python riêng trên PowerShell.

```powershell
$krakenEnv = Join-Path $env:LOCALAPPDATA 'lab3-kraken'
uv venv --python 3.12 $krakenEnv
uv pip install --python (Join-Path $krakenEnv 'Scripts\python.exe') --torch-backend cpu kraken==7.3
$env:LAB3_KRAKEN_COMMAND = Join-Path $krakenEnv 'Scripts\kraken.exe'
```

Khởi động lại backend trong cùng cửa sổ PowerShell rồi chọn **Kraken**. Cả hai bộ tách cục bộ xử lý ảnh trên máy chạy backend.

### Chạy demo hoặc phát triển giao diện

- **Demo giao diện khi chưa có checkpoint.** Chạy bước 1 và bước 3. Dùng chế độ **Ảnh một dòng** để thử chỉnh sửa và sao chép văn bản mẫu.
- **Phát triển giao diện.** Giữ backend chạy ở cổng 8001. Trong cửa sổ PowerShell khác, đặt `$env:VITE_API_TARGET = 'http://127.0.0.1:8001'` rồi chạy `npm.cmd --prefix frontend run dev`. Mở địa chỉ Vite in ra.

## Kiểm tra

```powershell
uv run --extra ocr pytest
npm.cmd --prefix frontend run typecheck
npm.cmd --prefix frontend run build
```

Các test checkpoint tạo trọng số kiểm thử từ định nghĩa model trong notebook, đối chiếu kết quả suy luận và gửi ảnh qua API. Các test này chạy cục bộ với `--extra ocr`.

### Kết quả kiểm tra ảnh nguyên trang

- **Tách dòng.** Trang thử ghép từ ba dòng chữ dạng viết tay cho kết quả 3/3 dòng theo đúng thứ tự trên ảnh thẳng, ảnh xoay 4° và ảnh có ô kẻ nhạt. Ảnh trắng trả `no_lines`. Với ô kẻ đậm, bộ tách gộp cả trang vào một vùng. Với nét nối giữa hai dòng, bộ tách gộp hai dòng đó.
- **Nhận dạng.** Cả năm checkpoint trả bản chép cho ba vùng trên mẫu thẳng. Kết quả có lỗi ký tự, khoảng trắng và dấu câu. Ví dụ M4 Global trả `Every notebook tells a different story .` cho câu `Every notebook tells a different story.`. Đây là phép thử tích hợp bằng trang ghép, chưa đo độ chính xác trên tập ảnh chụp trang viết tay.

Chế độ ảnh nguyên trang phù hợp với chữ tối trên nền sáng đều, bố cục một cột và khoảng cách rõ giữa các dòng. Ô kẻ đậm, nét chạm giữa các dòng, nhiều cột, bóng đổ hoặc ảnh méo phối cảnh có thể làm sai vùng cắt.

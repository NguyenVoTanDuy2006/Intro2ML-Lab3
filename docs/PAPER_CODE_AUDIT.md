# Đối chiếu bài báo với repo tác giả

**Ngày kiểm tra:** 02/11/2026  
**Bài báo:** Wang & Du, *Fast writer adaptation with style extractor network for handwritten text recognition*, *Neural Networks* 147 (2022), 42–52.  
**Repo:** `external/Fast-Writer-Adaptation/`, commit `5e868b55eafb7acdfef915b995ffb827fc5b03bd`.

## Kết luận ngắn

Repo là **một phần triển khai nhánh IAM tiếng Anh (HETR)**, có ảnh IAM, nhãn và split. Nó thể hiện luồng backbone → WID/SEN → adaptation, nhưng **chưa chạy nguyên trạng được** và **không đủ mã để tái tạo cả bốn hàng của Bảng 6**. Chưa có code nhánh CASIA tiếng Trung, checkpoint hay file khóa phiên bản dependency. Phần paper–code riêng cho HCTR/CASIA được ghi tại [`CHINESE_TRAINING_AUDIT.md`](chinese/CHINESE_TRAINING_AUDIT.md). Nhóm cần xác nhận và sửa các lỗi chặn chạy trước khi huấn luyện dài; mọi thay đổi phải được ghi vào báo cáo.

## 1. Ánh xạ paper → code

| Nội dung trong paper | Vị trí code | Đánh giá |
|---|---|---|
| IAM gồm 6.161 train, 900 validation1, 940 validation2, 1.861 test; số người viết 283/46/43/128 (Bảng 3, tr. 48). | `data/IAM/split/*.txt`, `data/IAM/img2id.txt`, `configure/IAM_dataset.py:7–20` | **Khớp ở danh sách split.** Đếm được đúng số dòng và số người viết; các tập không trùng ảnh hoặc người viết. |
| Ảnh dòng kích thước 124 × 1751 cho HETR (mục 4.3, tr. 50). | `train_CTC_HAM_Vis_Contex.py:109–115`, `train_WID.py:93–99`, `train_FWA.py:122–128` | **Khớp cấu hình kích thước.** Cần xác nhận tensor sau tiền xử lý khi chạy thật. |
| Backbone CNN + hai BiLSTM, CTC loss (mục 3.1, 4.3). | `model/model.py:54–246`, `train_CTC_HAM_Vis_Contex.py:31–47,132–141` | **Khớp ý chính.** CNN gồm nhiều khối, hai BiLSTM, đầu ra ký tự và CTC. |
| HAM kết hợp chú ý theo kênh và theo vị trí; ghép visual/context features (Hình 3–4). | `model/model.py:21–52,130–158,234–245` | **Có triển khai.** `SELayer` và `SimAM` được dùng trong CNN; đặc trưng CNN được nối với đầu ra BiLSTM. |
| SEN học ID người viết bằng identification loss; IAM dùng CNN + một BiLSTM (mục 3.2, 4.3). | `model/model.py:248–291`, `train_WID.py:34–55,88–125` | **Khớp ý chính.** WID phân loại 283 người viết train, sau đó lấy vector trước lớp phân loại làm đặc trưng phong cách. |
| Chia 500 mẫu từ IAM train để kiểm tra SEN vì ID validation thuộc người viết khác (mục 4.3). | `data/IAM/split/trainset_shuf_trainid.txt` và `trainset_shuf_cvid.txt`; `configure/IAM_dataset.py:11,16,43–54` | **Có split 5.661/500.** Sau bộ lọc trạng thái `ok`, còn 4.970/449 tên ảnh; loader có thể bỏ thêm ảnh nếu đọc lỗi. |
| Ba giai đoạn: huấn luyện backbone, SEN, rồi adaptation (Algorithm 1–2). | `train_CTC_HAM_Vis_Contex.py`, `train_WID.py`, `train_FWA.py`, `test.py` | **Có khung ba giai đoạn.** Script adaptation cần checkpoint từ hai giai đoạn đầu nhưng đường dẫn đang là placeholder. |
| Vector phong cách biến đổi và cộng vào feature map CNN như bias (mục 3.2, công thức 15–20). | `model/model.py:293–327` và `model/model.py:121–151` | **Có bản IAM chỉ dùng vector global**, tạo ba bias 32 kênh và cộng ở ba lớp đầu. Paper mô tả cả đặc trưng global và local; repo không thấy nhánh local theo (h_{t\pm\tau}). Cần ghi rõ phạm vi triển khai khi báo cáo. |
| Backbone IAM: batch 20, RMSProp 0,0005, 400 epoch (mục 4.3). | `train_CTC_HAM_Vis_Contex.py:101–105,137–139` | **Khớp tham số được nêu.** |
| SEN IAM: batch 64, RMSProp 0,0005, 400 epoch (mục 4.3). | `train_WID.py:88–91,103–125` | **Khớp tham số được nêu.** |
| CER và WER, lỗi thay thế/chèn/xóa chia số ký tự hoặc từ chuẩn (mục 4.1). | `utils.py:5–10`, các hàm `val`/`test` | **Khớp công thức tổng quát.** Code dùng edit distance của NLTK và cộng số lỗi/mẫu chuẩn toàn tập. Có lỗi indexing ở validation của adaptation, xem dưới. |
| Bảng 6 gồm baseline, `+HAM`, `+HAM +Vis`, `+HAM +Vis +SEN`. | `model/model.py:54–246`, `train_CTC_HAM_Vis_Contex.py`, `train_FWA.py` | **Chưa đủ ablation.** Model backbone đã bật HAM và visual fusion; không có cờ tắt riêng từng thành phần để chạy trực tiếp hai hàng đầu. |
| Thí nghiệm CASIA-HWDB/ICDAR2013 (mục 4.2). | Không có loader/model/script CASIA trong repo. | **Không được công khai tại repo này.** Không thể tái tạo nhánh tiếng Trung chỉ bằng repo đã clone; xem [`CHINESE_TRAINING_AUDIT.md`](chinese/CHINESE_TRAINING_AUDIT.md) để biết chi tiết protocol và khoảng trống. |

### Luồng chạy dự kiến từ repo

1. `configure/IAM_dataset.py` đọc danh sách split, `lines.txt`, ảnh PNG và ID người viết; `myDataset.py` tiền xử lý và tăng cường dữ liệu.
2. `train_CTC_HAM_Vis_Contex.py` huấn luyện backbone `HAM + Vis` bằng CTC.
3. `train_WID.py` huấn luyện WID/SEN dự đoán writer ID. Khi adaptation, `WIDNN(..., ADA=True)` trả vector phong cách 256 chiều thay vì logits ID.
4. `train_FWA.py` tải hai checkpoint, dùng `Bridge` biến vector phong cách thành ba bias và huấn luyện mô hình thích nghi bằng CTC.
5. `test.py` dự kiến tính CER/WER trên IAM test, nhưng hiện có lỗi cú pháp và đường dẫn checkpoint chưa điền.

## 2. Dữ liệu thực tế trong repo

- Repo chứa **13.353 ảnh PNG IAM** (khoảng 1,3 GB toàn repo), `lines.txt`, `img2id.txt` và các file split. Đây là dữ liệu IAM, **không phải dataset mới** theo yêu cầu Lab 03.
- Danh sách bốn split chính có đúng **9.862 tên ảnh** và **500 người viết** như Bảng 3; không thấy trùng ảnh/người viết giữa các split. Tất cả tên ảnh trong bốn split đều có file PNG.
- `configure/IAM_dataset.py:70` **bỏ qua dòng có trạng thái `err`** trong `lines.txt`. Số tên ảnh có trạng thái `ok` trong các split lần lượt là **5.419 train, 747 validation1, 792 validation2, 1.480 test**, tổng **8.438**. Loader có thể bỏ thêm ảnh nếu đọc lỗi. Bảng 3 liệt kê kích thước split *trước khi lọc*. Cần ghi cả hai con số khi mô tả dữ liệu và kiểm tra liệu đây có phải đúng tập mẫu tác giả dùng để báo cáo Bảng 6.
- Split WID trong repo có 5.661 train + 500 holdout trước khi lọc `err`; sau bộ lọc trạng thái `ok` còn **4.970 + 449** tên ảnh. Hai danh sách không trùng nhau và đều lấy từ tập train IAM.

## 3. Vấn đề chặn chạy hoặc làm sai kết quả

| Mức độ | Bằng chứng | Tác động / việc cần xác minh |
|---|---|---|
| **Chặn test** | `test.py:46` có dấu hai chấm Unicode `：`; kiểm tra AST báo `SyntaxError`. | Script test chưa thể import/chạy nguyên trạng. |
| **Chặn huấn luyện** | Ba script train mở file trong `./train_loss/` ngay lúc import (`train_CTC_HAM_Vis_Contex.py:15`, `train_WID.py:13`, `train_FWA.py:15`), nhưng repo không có thư mục này; các script cũng lưu vào `./weights/...` chưa tồn tại. | Cần tạo cấu trúc đầu ra trước khi chạy hoặc sửa script tạo thư mục. |
| **Chặn batch** | `configure/Preprocessing.py:25–43` tạo tensor ảnh `[B, C, H, W]` rồi gọi `pack_padded_sequence` với `lengths` là **chiều rộng ảnh**; các script sau đó dùng `img.data.unsqueeze(1)` trước CNN. | Luồng tensor không nhất quán: `pack_padded_sequence` xem chiều thứ hai là chiều thời gian, trong khi chiều thứ hai ở đây là channel. Cần thử riêng một batch và chuẩn hóa lại collate/input CNN. Chưa thể xác nhận bằng runtime do môi trường hiện chưa cài PyTorch. |
| **Chặn adaptation** | `model/model.py:297,313–316` gán `self.relu = nn.ReLU(inplace=True)` (thiếu `()`), rồi gọi `self.relu(x_g)` trong `Bridge.forward`. | Đây là lớp `ReLU`, không phải instance module; `Bridge.forward` không thực hiện phép ReLU như dự kiến. Cần kiểm tra bằng forward pass sau khi có PyTorch. |
| **Chặn nạp checkpoint** | `train_FWA.py:20–21,169–170` đặt checkpoint bằng `./weights/` (một thư mục); `test.py:17–21,107–115` cũng trỏ vào thư mục. Repo không kèm trọng số và không có file manifest chọn epoch tốt nhất. | Phải huấn luyện từ đầu, chọn checkpoint bằng validation rồi điền đường dẫn file cụ thể. |
| **Sai CER/WER validation adaptation** | `train_FWA.py:98–108`: trong nhánh batch nhiều mẫu, vòng lặp theo `k` nhưng dùng `transcr[0]` thay vì nhãn của mẫu `k`. | CER/WER validation sai; có thể chọn sai checkpoint. |
| **Đánh giá thiếu ổn định** | `train_WID.py:97–99` đặt `data_shuffle=True` cả trên WID validation; `configure/Preprocessing.py:53–65` tăng cường ngẫu nhiên khi cờ này bật. | Accuracy WID validation thay đổi theo lần chạy, khó chọn checkpoint công bằng. |
| **Thiếu khả năng tái lập** | Không có `requirements.txt`/environment lock, seed, checkpoint đi kèm, hoặc hướng dẫn cài đặt chi tiết. Máy kiểm tra hiện chưa cài `torch`, `torchvision`, `nltk`, `skimage`, `lmdb`, `PIL`. | Chưa thể đo thời gian/VRAM hay kiểm tra forward pass, đào tạo hoặc CER/WER thực tế. Cần dựng môi trường có phiên bản dependency xác định. |

### Khác biệt phương pháp cần làm rõ trước khi viết báo cáo

- Mục 3.2 của paper trình bày cả phong cách **global** và **local**; `WIDNN.forward(ADA=True)` chỉ trả vector global sau mean pooling (`model/model.py:281–288`), và `Bridge.forward` chỉ nhận vector này (`model/model.py:310`). Có thể đây là biến thể IAM của tác giả; **không nên mô tả code IAM như đã triển khai đầy đủ công thức global + local**.
- Algorithm 1 và phần CASIA mô tả huấn luyện adaptation chủ yếu cập nhật SEN/các lớp mới, trong khi optimizer của `train_FWA.py:175` chứa **cả backbone**. Mục 4.3 không nói rõ tham số nào được đóng băng trên IAM. Cần xác định giao thức nhóm sẽ dùng và ghi lại khác biệt.
- Paper nêu SEN IAM gồm bốn khối convolution với số kênh `[16, 32, 64, 128]`; code `WIDNN.cnn` có sáu `ConvBlock` với kênh `[16, 32, 64, 64, 64, 128]` (`model/model.py:252–263`). Có thể các lớp 64 là phần bổ sung trong khối; cần đối chiếu Hình 4 và nêu cụ thể khi mô tả kiến trúc.
- Code augmentation có các giá trị xoay/shear nêu trong paper (`configure/Preprocessing.py:13–14,53–65`) và thêm `RandomAffine` (`configure/myDataset.py:46–52`); cần ghi cả hai khi báo cáo cấu hình chạy thực tế.

## 4. Thứ tự xử lý đề nghị cho nhóm

1. **Duy:** dùng bảng trên làm đối chiếu paper–code; chốt phạm vi tái tạo là `+HAM +Vis` so với `+HAM +Vis +SEN`, hoặc bổ sung ablation để có cả bốn hàng Bảng 6. Ghi commit repo gốc, thay đổi và cấu hình trong nhật ký thí nghiệm.
2. **Nhân:** xác nhận tập `ok`/`err`, số mẫu loader thực tế, split người viết và định dạng dataset mới. Không dùng IAM trong repo để thay cho yêu cầu dataset mới.
3. **Đạt:** kiểm tra batch tensor và backbone trên một batch; xác định cách tạo baseline/`+HAM` nếu nhóm cần đủ Bảng 6.
4. **Khang:** kiểm tra WID/SEN, `Bridge` và nạp checkpoint bằng forward pass; đối chiếu global/local style và chính sách đóng băng backbone.
5. **Vân Anh:** sửa/kiểm tra đường đánh giá trên một batch có nhiều mẫu; xác nhận CER/WER và cách chọn checkpoint, sau đó khóa cùng một metric cho mọi thí nghiệm.

**Giới hạn kiểm tra:** Đã clone repo, kiểm tra AST cho các file Python và thống kê dữ liệu bằng thư viện chuẩn. Chưa cài dependency, chưa chạy huấn luyện hay suy luận; các nhận định về lỗi tensor/forward được suy ra từ luồng code và cần xác nhận bằng smoke test khi dựng môi trường.

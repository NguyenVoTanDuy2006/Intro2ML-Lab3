# Audit huấn luyện tiếng Trung (CASIA-HWDB)

**Ngày kiểm tra:** 24/11/2026

**Paper:** Z.-R. Wang và J. Du, “Fast writer adaptation with style extractor network for handwritten text recognition,” *Neural Networks* 147 (2022), 42–52.
**Code đối chiếu:** `external/Fast-Writer-Adaptation/`, commit `5e868b55eafb7acdfef915b995ffb827fc5b03bd`.

## Kết luận

Paper mô tả nhánh nhận dạng chữ viết tay tiếng Trung (HCTR) trên CASIA-HWDB, dùng hệ nhận dạng dựa trên parsimonious HMM và SEN để thích nghi theo người viết. Repo được cung cấp chỉ công bố pipeline HETR tiếng Anh trên IAM: loader, cấu hình, bộ ký tự, các script train và dữ liệu đều gắn với IAM. Không có nhánh CASIA/HWDB, mô hình 22.080 trạng thái HMM, hoặc pipeline ảnh frame 48×48. Vì vậy **không thể tái tạo huấn luyện tiếng Trung từ repo hiện tại**. Paper cung cấp một phần giao thức, nhưng không thay thế code, dữ liệu và các chi tiết còn thiếu.

## Paper mô tả nhánh tiếng Trung như thế nào?

### Dữ liệu và đánh giá

Mục 4.1 nêu dùng các bộ ký tự rời HWDB1.0–1.2 cùng tập train của các bộ văn bản HWDB2.0–2.2. Bảng 2 ghi số người viết và số ký tự/dòng. Paper nói tổng cộng có 7.360 lớp gồm ký tự Trung, ký hiệu và lớp rác. Tập thi ICDAR2013 gồm 3.432 dòng do 60 người viết không xuất hiện trong tập train, được dùng làm evaluation set. [Paper, mục 4.1, tr. 48, Bảng 2](../../requirement/Fast%20writer%20adaptation%20with%20style%20extractor%20network%20for%20handwritten%20text%20recognition.pdf#page=7)

| Dataset | Người viết | Dòng | Ký tự/lớp |
|---|---:|---:|---:|
| HWDB1.0 | 420 | — | 1.680.258 / 3.866 |
| HWDB1.1 | 300 | — | 1.172.907 / 3.755 |
| HWDB1.2 | 300 | — | 1.041.970 / 3.319 |
| HWDB2.0 | 419 | 20.495 | 538.868 / 1.222 |
| HWDB2.1 | 300 | 17.292 | 429.553 / 2.310 |
| HWDB2.2 | 300 | 14.443 | 380.993 / 1.331 |

Paper lưu ý writer của tập văn bản trùng với writer trong tập ký tự, nên không được cộng số writer giữa các phiên bản dataset. ICDAR2013 được mô tả rõ là đánh giá trên 60 writer độc lập. Paper không cung cấp manifest đầy đủ các writer/sample dùng cho từng giai đoạn.

### Mạng nhận dạng chính

Ở mục 4.2, tác giả lấy mạng writer-independent và chiến lược huấn luyện từ Wang, Du và cộng sự (2020) làm stem recognition network. Hệ nhận dạng dựa trên parsimonious HMM: mỗi ký tự trung bình được mô hình hóa bằng ba tied HMM states; ảnh được chuyển thành các frame đã chuẩn hóa kích thước 40×40, thêm lề thành 48×48. DCNN phân loại 7.360×3 = 22.080 lớp đầu ra. Đây là nhận dạng frame/HMM, khác pipeline CTC nhận dạng nguyên dòng trên IAM. [Paper, mục 4.2, tr. 48–49](../../requirement/Fast%20writer%20adaptation%20with%20style%20extractor%20network%20for%20handwritten%20text%20recognition.pdf#page=7)

Mục 4.1 nói các thí nghiệm dùng cả Kaldi và PyTorch, nhưng paper không chỉ rõ phần nào chạy ở toolkit nào. Trong checkout đang audit không có recipe Kaldi hay script HMM; README chỉ hướng dẫn ba script IAM/PyTorch bên dưới.

### SEN pretraining và adaptation

Paper mô tả SEN HCTR là CNN + GRU. Theo Bảng 4, CNN nhận frame 1×48×48; số kênh tăng từ 50 lên 250, kernel thông thường là 3×3, tầng cuối 1×1, max-pooling dùng cửa sổ 3×3 và stride 2. GRU có hidden size 200. Mean pooling tạo vector global style; fully connected 200×1836 dự đoán writer ID. SEN còn lấy local style ở các frame lân cận `t±τ`, ghép với global style rồi chuyển thành bias cho convolution. Bảng 5 khảo sát `τ=0…3` và hai cách ghép global/local. [Paper, mục 3.2 và 4.2.1, tr. 47–50, Bảng 4–5](../../requirement/Fast%20writer%20adaptation%20with%20style%20extractor%20network%20for%20handwritten%20text%20recognition.pdf#page=8)

Paper nêu giao thức pretraining SEN:

- Xáo trộn ảnh hoàn chỉnh; dùng **3.800.000 ảnh train** và **132.197 ảnh development**.
- Tách writer giữa dữ liệu văn bản và ký tự rời; lớp cuối có **1.836 writer IDs**.
- SGD, learning rate đầu **0,1**, momentum **0,9**, weight decay **10⁻⁴**. Mỗi **4 triệu bước**, nhân learning rate với **0,92**; dừng khi IDL loss trên development không còn thay đổi đáng kể.

Sau khi pretrain stem recognizer và SEN, paper joint-optimize: bỏ lớp dự đoán ID của SEN, cố định tham số stem recognition network, chỉ cập nhật transformation layers, adaptation layers và SEN. Dùng SGD, learning rate **0,001**, momentum **0,9**, weight decay **0,5**. [Paper, mục 4.2, tr. 49](../../requirement/Fast%20writer%20adaptation%20with%20style%20extractor%20network%20for%20handwritten%20text%20recognition.pdf#page=8)

**Điểm cần xác minh khi tái tạo:** cùng đoạn này nói các tham số SGD “giống như trước”, nhưng ghi weight decay **0,5**, trong khi đoạn pretraining SEN ngay trước đó ghi **10⁻⁴**. Audit giữ nguyên con số in trong paper; không tự chọn một trong hai giá trị.

Bảng 5 báo cáo baseline CER **9,17%**; với `τ=3`, Connection 2 đạt **8,71%**. Phần diễn giải nói joint training hai epoch đưa CER xuống **8,51%**, giảm tương đối 7%. Đây là số paper, chưa được xác minh bằng code trong repo này. Bảng này không báo WER cho HCTR. [Paper, mục 4.2.1, tr. 49–50, Bảng 5](../../requirement/Fast%20writer%20adaptation%20with%20style%20extractor%20network%20for%20handwritten%20text%20recognition.pdf#page=8)

## Đối chiếu với code trong repo

| Yêu cầu HCTR theo paper | Bằng chứng trong repo | Kết quả |
|---|---|---|
| CASIA HWDB1.0–1.2, HWDB2.0–2.2; ICDAR2013 để đánh giá | `external/Fast-Writer-Adaptation/data/` chỉ có `IAM/` và split IAM. Không tìm thấy loader/file CASIA, HWDB hoặc ICDAR2013. | **Không có dữ liệu hoặc loader tiếng Trung.** |
| Frame 40×40 → 48×48; 22.080 HMM-state classes | `train_CTC_HAM_Vis_Contex.py:18–20, 109–115` dùng alphabet Latin/ký hiệu và ảnh IAM 124×1751; CTC loss tại `:31–47`. | **Khác biểu diễn đầu vào và đầu ra.** |
| Stem nhận dạng parsimonious HMM / writer-independent DCNN | `model/model.py:54–246` định nghĩa `HAMVisContexNN`: CNN, hai BiLSTM, visual/context features; script train dùng `CTCLoss`. | **Đây là backbone HETR/CTC, không phải stem HCTR/HMM.** |
| SEN với 1.836 writer IDs, GRU và global/local style | `train_WID.py:89–125` dùng `num_class=len(ids)` từ map IAM ở `:16–30`; `model/model.py:248–291` dùng CNN + BiLSTM và global pooling. | **SEN code là cấu hình IAM, không khớp SEN HCTR/GRU và 1.836 IDs.** |
| Pretrain SEN bằng SGD, sau đó cố định stem và joint-train | `train_WID.py:125` dùng RMSprop; `train_FWA.py:116–118, 163–176, 183–215` đặt 400 epoch và RMSprop trên cả recognizer, ID net, bridge. | **Optimizer, lịch và chính sách cập nhật không khớp giao thức HCTR.** |
| Local style `t±τ` và Connection 1/2 | `model/model.py:286–288, 293–327` trả global pooled vector và tạo ba bias từ vector này; không có nhánh local style theo frame. | **Không thấy cơ chế local-style CASIA.** |
| Đánh giá ICDAR2013 | `test.py:86–95` khởi tạo `myDataset(data_type='IAM', ...)`; `configure/IAM_dataset.py:7–20, 39–60` chỉ định đường dẫn/split IAM. | **Không có pipeline ICDAR2013.** |

README giới thiệu rõ repo là task HETR trên IAM, với ba script `train_CTC_HAM_Vis_Contex.py`, `train_WID.py`, `train_FWA.py` (`README.md:7–25`). Dataset wrapper hiện có nhánh IAM, ICFHR2014 và synlines (`configure/myDataset.py:26–44`); các script train không gọi hai loại dữ liệu sau.

## Các chi tiết còn thiếu để tái tạo

Paper cung cấp một phần siêu tham số SEN/adaptation, nhưng chưa đủ thành recipe HCTR độc lập:

1. Kiến trúc/huấn luyện stem recognition network được dẫn sang Wang, Du và cộng sự (2020), không mô tả lại đầy đủ. Cần lấy paper/code gốc để biết chính xác mô hình, HMM và decoding.
2. Mục 4.2 không nêu đầy đủ cách trích xuất frame 40×40, chuẩn hóa pixel, map ký tự/lớp rác thành 7.360 lớp, hoặc chi tiết tying/decoding của HMM.
3. Có số lượng train/development cho SEN nhưng không có danh sách mẫu/writer hay quy tắc tái lập phép chia 1.836 writer IDs. Chỉ nói writer text và isolated-character được tách nhau.
4. Quy tắc dừng pretraining SEN được mô tả định tính; không có ngưỡng, epoch hay seed. Cũng không có lịch train riêng đầy đủ cho stem HMM.
5. Cần xác nhận chính xác split văn bản CASIA và protocol tính CER trên ICDAR2013; không suy ra các chi tiết này từ split IAM.

Đây là giới hạn của paper và repo đã kiểm tra, không chứng minh rằng không có implementation khác ở nơi khác.

## Bước tiếp theo cho nhóm

- Không dùng script IAM để tuyên bố đã tái tạo thí nghiệm tiếng Trung; chỉ dùng chúng làm tham khảo thiết kế tổng quát SEN/adaptation.
- Nếu nhóm chọn HCTR, tìm implementation CASIA-HWDB gốc hoặc triển khai nhánh riêng trong `src/lab3/`; xác nhận quyền truy cập và điều khoản sử dụng CASIA/ICDAR2013.
- Ghi manifest writer/sample cho train, development và test; lưu code chuyển ảnh thành frame 48×48, mapping 22.080 labels và decoder HMM. Dùng ICDAR2013 làm đánh giá cuối, không chọn checkpoint trên đó.
- Báo cáo rõ phần tái hiện đúng paper và phần giả định/biến thể. Nếu không lấy được code/data hoặc thiếu thời gian, báo cáo kết quả IAM là nhánh HETR và ghi HCTR ngoài phạm vi chạy được từ repo hiện tại.

## Tài liệu đã kiểm tra

- Paper PDF: [`requirement/Fast writer adaptation with style extractor network for handwritten text recognition.pdf`](../../requirement/Fast%20writer%20adaptation%20with%20style%20extractor%20network%20for%20handwritten%20text%20recognition.pdf), mục 4.1–4.2.1, tr. 48–50.
- Repo code: `external/Fast-Writer-Adaptation/`, commit nêu đầu tài liệu; README, script train/test, `configure/`, `model/` và danh sách file/dataset trong `data/`.
- Đây là đọc tĩnh paper/code và kiểm kê file; không cài môi trường, chạy train hoặc xác minh CER bằng inference.

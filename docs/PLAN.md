# Kế hoạch thực hiện Lab 03

**Thời gian:** 26/10/2026–04/12/2026  
**Hạn chốt code và kết quả:** 27/11/2026  
**Hạn nộp nội bộ:** 03/12/2026 (ngày 04/12 dành cho sự cố)

## 1. Phạm vi và yêu cầu

- Bài báo: *Fast writer adaptation with style extractor network for handwritten text recognition* (Wang và Du, 2022).
- Ưu tiên tái tạo thí nghiệm nhận dạng chữ viết tay tiếng Anh trên **IAM**, vì repo tác giả có code cho nhánh này. Không mặc định tái tạo toàn bộ thí nghiệm CASIA tiếng Trung.
- Mục tiêu tái tạo: so sánh mô hình nhận dạng gốc với mô hình có **SEN** bằng CER và WER. Bảng 6 của bài báo báo cáo trên tập test IAM: baseline **CER 6,39% / WER 22,03%**; `HAM + Vis + SEN` **CER 5,30% / WER 18,50%**. Đây là mốc tham khảo, không phải cam kết đạt đúng số.
- **Bắt buộc** đánh giá trên ít nhất một dataset khác các dataset đã dùng trong bài báo (IAM và CASIA/ICDAR2013). Ghi nguồn, cách xử lý và giao thức đánh giá; không so sánh trực tiếp kết quả của hai dataset như cùng một giao thức.
- Kế hoạch hiện giả định nhóm chọn **Option 2: cải tiến mô hình hoặc pipeline**. Nhóm cần chốt lựa chọn này trước 15/11. Chỉ thay một yếu tố chính và so sánh công bằng với bản gốc trên cùng split, metric và điều kiện huấn luyện.
- Được tái sử dụng code/trọng số công khai nếu ghi nguồn. Nhóm phải có code chạy được, hiểu được luồng thực thi và viết hướng dẫn tái tạo kết quả.

## 2. Phân công và phần paper cần đọc

| Người | Trách nhiệm chính | Phần paper cần nắm chắc |
|---|---|---|
| **Duy (A) – điều phối và paper** | Đối chiếu paper–code, quản lý cấu hình và log thí nghiệm, ghép báo cáo. Hỗ trợ tích hợp khi cần. | **Toàn bài**: bài toán, đóng góp, kiến trúc, thí nghiệm, hạn chế. |
| **Nhân (B) – dữ liệu** | IAM, dataset mới, tiền xử lý, split và kiểm tra rò rỉ dữ liệu. | Mục dataset/metric; cách chia tập theo người viết, định dạng ảnh và nhãn. |
| **Đạt (C) – mô hình nhận dạng** | Baseline, `+HAM`, `+HAM + Vis`, checkpoint và lệnh huấn luyện. | Backbone, HAM, visual/context features, CTC và chiến lược huấn luyện. |
| **Khang (D) – SEN và adaptation** | Huấn luyện WID/SEN, ghép SEN, mô hình cuối và phiên bản cải tiến. | SEN, identification loss, phép ghép đặc trưng phong cách và joint training. |
| **Vân Anh (E) – đánh giá** | CER/WER, bảng kết quả, phân tích lỗi, đánh giá dataset mới và đối chứng cải tiến. | Giao thức thí nghiệm, Bảng 6 và cách diễn giải kết quả. |

Trong tuần đầu, Duy tổ chức một buổi 60–90 phút để mỗi người giải thích phần mình. Cả nhóm phải hiểu được luồng **ảnh → backbone/SEN → dự đoán → CER/WER**, dù đã chia người chịu trách nhiệm chính.

## 3. Lịch công việc theo tuần

### Tuần 1: 26/10–01/11 — kiểm tra khả năng chạy

| Người | Việc bàn giao |
|---|---|
| **Duy (A)** | Bảng đối chiếu Bảng 6 với script của repo: đầu vào, cấu hình mô hình, loss, metric, tham số. Tạo bảng theo dõi các lần chạy. |
| **Nhân (B)** | Xác nhận tải được IAM; kiểm tra ảnh, nhãn và ID người viết. Khảo sát ít nhất hai dataset mới và chọn một bộ có nhãn phù hợp. |
| **Đạt (C)** | Thiết lập môi trường, chạy thử mô hình trên vài mẫu, ghi lỗi dependency/đường dẫn/GPU; đo thời gian một batch hoặc epoch thử. |
| **Khang (D)** | Đọc `train_WID.py` và `train_FWA.py`; xác định đầu vào/đầu ra SEN và vị trí ghép vào backbone; thử forward pass. |
| **Vân Anh (E)** | Kiểm tra cách tính CER/WER với vài ví dụ tính tay; định dạng lưu dự đoán, nhãn và kết quả. |

**Mốc 01/11:** chạy được luồng nhỏ từ ảnh đến dự đoán và CER/WER; biết dataset mới sẽ dùng và ước lượng thời gian huấn luyện. Nếu chưa đạt, ưu tiên sửa pipeline trước khi chạy dài.

### Tuần 2: 02/11–08/11 — dữ liệu IAM và baseline

| Người | Việc bàn giao |
|---|---|
| **Duy (A)** | Nháp Problem, Related Work, Method; chốt cấu hình chuẩn và cách đặt tên thí nghiệm/checkpoint. |
| **Nhân (B)** | Pipeline IAM và train/validation/test; thống kê số mẫu, kiểm tra người viết không xuất hiện ở nhiều tập; bàn giao data loader cho Đạt/Khang. |
| **Đạt (C)** | Huấn luyện baseline, nếu kịp chạy `+HAM`; lưu checkpoint, seed, log và CER/WER validation. |
| **Khang (D)** | Huấn luyện WID/SEN. Dùng mẫu từ **training writers** để chọn mô hình WID, vì writer ID ở validation/test IAM khác training writers. |
| **Vân Anh (E)** | Đánh giá checkpoint của Đạt; lập bảng gồm cấu hình, dataset, split, CER, WER, thời gian và checkpoint. |

**Mốc 08/11:** có baseline IAM và kết quả CER/WER có thể tạo lại bằng lệnh trong README.

### Tuần 3: 09/11–15/11 — mô hình có SEN

| Người | Việc bàn giao |
|---|---|
| **Duy (A)** | Ghi các khác biệt paper–code trong báo cáo; cùng Vân Anh chốt một giả thuyết cải tiến có thể kiểm nghiệm trong thời gian còn lại. |
| **Nhân (B)** | Tải dataset mới, kiểm tra định dạng ảnh/nhãn, thử đưa 20–50 mẫu qua pipeline. |
| **Đạt (C)** | Hoàn thành `+HAM + Vis`; bàn giao checkpoint backbone tốt nhất cho Khang; hỗ trợ sửa lỗi tích hợp. |
| **Khang (D)** | Huấn luyện và đánh giá `+HAM + Vis + SEN`; lưu checkpoint của từng thành phần và lệnh inference. |
| **Vân Anh (E)** | So sánh các cấu hình với Bảng 6; chọn ví dụ dự đoán và lỗi điển hình. |

**Mốc 15/11:** có kết quả IAM của mô hình không SEN và có SEN, hoặc ghi rõ trở ngại cùng phương án đánh giá tương đương. Chốt hướng cải tiến.

### Tuần 4: 16/11–22/11 — dataset mới và đóng góp riêng

| Người | Việc bàn giao |
|---|---|
| **Duy (A)** | Viết Experimental Setup; kiểm tra mọi số liệu trong báo cáo có log và checkpoint tương ứng. |
| **Nhân (B)** | Bộ chuyển đổi dataset mới; tài liệu về nguồn, quyền sử dụng, nhãn, tiền xử lý và split. |
| **Đạt (C)** | Chạy bản gốc làm đối chứng cho cải tiến, giữ cùng dữ liệu, seed, metric và ngân sách huấn luyện. |
| **Khang (D)** | Triển khai và chạy phiên bản cải tiến; ghi rõ phần code thay đổi. |
| **Vân Anh (E)** | Đánh giá trên dataset mới; lập bảng gốc–cải tiến, thống kê lỗi và biểu đồ nếu hữu ích. |

**Mốc 22/11:** có kết quả IAM, dataset mới và so sánh cải tiến với bản gốc. Nếu cải tiến không giúp tăng điểm, báo cáo trung thực và phân tích nguyên nhân.

### Tuần 5: 23/11–27/11 — chốt kỹ thuật

| Người | Việc bàn giao |
|---|---|
| **Duy (A)** | Ghép báo cáo IEEE đủ mục; kiểm tra trích dẫn paper, code và dataset. |
| **Nhân (B)** | Rà soát số mẫu, nhãn, split và đường dẫn tải; viết mục Data Preparation trong README. |
| **Đạt (C)** | Dọn lệnh huấn luyện backbone/checkpoint; để người khác chạy thử theo README. |
| **Khang (D)** | Dọn lệnh SEN, inference và cải tiến; kiểm tra checkpoint tạo ra từng bảng kết quả. |
| **Vân Anh (E)** | Khóa bảng kết quả, hình và ví dụ dự đoán; chạy lại lệnh đánh giá cuối. |

**Mốc 27/11:** đóng băng code và số liệu. README chỉ rõ cách tạo lại các bảng chính; có bản nháp báo cáo đầy đủ.

### Tuần 6: 28/11–03/12 — báo cáo, video và nộp

| Người | Phần trình bày và kiểm tra |
|---|---|
| **Duy (A)** | Biên tập báo cáo theo mẫu IEEE, kiểm tra đủ Abstract đến References; ghép kịch bản video. |
| **Nhân (B)** | Trình bày dataset, split, tiền xử lý và dataset mới. |
| **Đạt (C)** | Demo backbone/baseline và giải thích huấn luyện. |
| **Khang (D)** | Demo SEN, adaptation, cải tiến và các khác biệt với paper. |
| **Vân Anh (E)** | Trình bày CER/WER, bảng kết quả, phân tích lỗi và kết luận. |

Cả nhóm kiểm tra video **không quá 30 phút**, link source/dataset, hướng dẫn cài đặt/chạy và file `[Group-ID].zip`. Nộp chậm nhất **03/12**.

## 4. Quy tắc phối hợp và quyết định sớm

1. Nhân bàn giao dữ liệu theo một định dạng cố định cho Đạt/Khang. Đạt bàn giao checkpoint backbone cho Khang. Mọi checkpoint được đánh giá bằng **cùng script của Vân Anh**.
2. Duy lưu bảng thí nghiệm chung: mã commit, dữ liệu/split, seed, tham số, checkpoint, metric và ghi chú lỗi. Không dùng kết quả không truy ngược được cấu hình.
3. Trong tuần 1 phải xác nhận **GPU, dung lượng bộ nhớ GPU, quyền truy cập dữ liệu và thời gian một epoch**. Bài báo dùng các đợt huấn luyện tới 400 epoch; lịch chỉ khả thi khi đã ước lượng tài nguyên. Nếu không thể chạy đủ, chốt phạm vi rút gọn sớm và giải thích trong báo cáo.
4. Không dùng tập test để chọn checkpoint hoặc tham số. Kiểm tra rò rỉ dữ liệu theo người viết; riêng WID cần tập xác thực có writer ID thuộc nhóm train.
5. Nếu nhóm đổi sang **Option 1: ứng dụng thực tế**, phải thay phần công việc cải tiến ở tuần 3–4 bằng ứng dụng hoạt động được và phép đo chứng minh cải thiện so với giải pháp hiện có. Các yêu cầu tái tạo và dataset mới vẫn giữ nguyên.

## 5. Nguồn chính

- Đề bài: [`requirement/Lab03.pdf`](../requirement/Lab03.pdf).
- Bài báo: [`requirement/Fast writer adaptation with style extractor network for handwritten text recognition.pdf`](../requirement/Fast%20writer%20adaptation%20with%20style%20extractor%20network%20for%20handwritten%20text%20recognition.pdf).
- Repo tác giả: <https://github.com/Wukong90/Fast-Writer-Adaptation>.

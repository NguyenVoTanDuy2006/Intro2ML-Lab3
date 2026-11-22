# Tổng hợp thí nghiệm FAST

**User:** Anonymous  
**Created:** 11/22/2026 18:02:21  
**Updated:** 11/22/2026 18:19:04  
**Exported:** 11/22/2026 18:19:31  
**Link:** [https://chatgpt.com/g/g-p-6ae8412d06cc8191b3dd825db38b9c28-intro2ml/c/6b02cbbc-e5e8-83ec-9fde-a371487f401c](https://chatgpt.com/g/g-p-6ae8412d06cc8191b3dd825db38b9c28-intro2ml/c/6b02cbbc-e5e8-83ec-9fde-a371487f401c)  

## Response:
11/22/2026, 6:04:20 PM · gpt-6-thinking

Tôi sẽ rà phần Experiments (Section 4), các bảng và sơ đồ kiến trúc trong bài FAST, rồi tổng hợp theo từng dataset và từng giai đoạn huấn luyện. Tôi sẽ tách rõ **tham số tác giả công bố**, **tham số chưa công bố** và **những điểm cần xác minh trước khi reproduce**, để tránh điền giả định vào cấu hình gốc.

Tôi đã đối chiếu các bảng cấu hình với sơ đồ kiến trúc. Có hai chỗ cần đặc biệt thận trọng khi reproduce: thông số `weight decay` ở giai đoạn joint training CASIA và kích thước ma trận GRU trong Table 4. Tôi cũng đã xác nhận repository chính thức có các script riêng cho backbone, SEN và FAST trên IAM; phần này sẽ giúp phân biệt cấu hình thực thi với mô tả trong bài.

> **Đọc hướng dẫn PDF để phân tích bài báo**
>
>
> **Đọc PDF và trích xuất chi tiết phân tích, thí nghiệm**
>
> 
>
> **Đã tìm kiếm 11 trang web**
>
> 
>
> **Trích xuất hình từ PDF trang chọn lọc**
>
>
> **Đã trích xuất và phân tích hình ảnh từ các trang PDF chọn lọc**
>
> 
>
> **Kiểm tra các điểm bất nhất**
>
> Tôi đang rà lại kích thước CNN, hình dạng GRU và các giá trị trong bảng. Một số chi tiết có vẻ sai hoặc bất thường, nên tôi muốn đối chiếu mã nguồn để phân biệt lỗi đánh máy với khác biệt triển khai.
>
> **Đã kiểm tra các điểm bất nhất**
>
> 
>
> **Đang tìm kiếm trên web**
>
> 
>
> **Đang tìm kiếm trên web**
>
> 
>
> **Đọc bài báo Fast Layout và siêu tham số**
>
>
> **Định hướng tổng hợp**
>
> Tôi sẽ phân biệt rõ thông tin được nêu trực tiếp với suy luận khi tái lập. Phần IAM có mô tả cụ thể hơn, còn CASIA vẫn thiếu mã nguồn đầy đủ và một số siêu tham số, nên cần ghi chú giới hạn.
>
> **Đã định hướng tổng hợp**
>
> 
>
> **Preparing IAM Architecture Verification Crop**
>
>
> **Phát hiện lỗi chú thích**
>
> Tôi đang ghi nhận một bất nhất đáng kể: hình IAM hiển thị lớp đầu ra `FC-22080`, con số không phù hợp với nhận dạng ký tự. Vì vậy, tôi sẽ đánh dấu đây là lỗi sao chép hoặc minh họa, không dùng làm siêu tham số.
>
> **Gom yêu cầu tái lập**
>
> Tôi đang chuẩn hóa các cấu hình thành bảng và YAML, đồng thời tách rõ giá trị được công bố, điểm mơ hồ và lỗi hình minh họa để tránh biến suy luận thành thông số chính thức.
>
> **Phát hiện lỗi chú thích và gom yêu cầu tái lập**
>
> 
>
> **Đã đọc Fast Layout, chuẩn bị IAM crop và phân tích ảnh**
>
> 
>
> Đã xử lý trong 4m 33s

# Phân tích toàn bộ thí nghiệm của FAST để Reproduce

**Bài báo\:** Fast writer adaptation with style extractor network for handwritten text recognition

- **Tác giả\:** Zi-Rui Wang, Jun Du
- **Tạp chí\:** Neural Networks, Volume 147 (2022), trang 42-52
- **DOI\:** [doi.org](https://doi.org/10.1016/j.neunet.2021.12.002?utm_source=chatgpt.com)
- **Phần phân tích chính\:** Section 3 (Proposed Method) và Section 4 (Experiments and Result Analysis), trang 45-51.
- **Mã nguồn tác giả\:** [Fast-Writer-Adaptation – GitHub](https://github.com/Wukong90/Fast-Writer-Adaptation?utm_source=chatgpt.com)

## 1\. Tổng quan thiết kế thí nghiệm

Tác giả thực hiện thí nghiệm trên **hai bài toán nhận dạng chữ viết tay ngoại tuyến**, tương ứng hai ngôn ngữ và hai kiến trúc nhận dạng khác nhau.

|  | Thí nghiệm tiếng Trung | Thí nghiệm tiếng Anh |
|--------|--------|--------|
| Bài toán | HCTR - Handwritten Chinese Text Recognition | HETR - Handwritten English Text Recognition |
| Dataset | CASIA-HWDB | IAM |
| Tập đánh giá | ICDAR2013 Competition | IAM Test |
| Backbone | CNN-PHMM | CNN-BiLSTM-CTC |
| Style extractor | CNN-GRU | CNN-BiLSTM |
| Loss nhận dạng | HMM-based loss | CTC loss |
| Loss học style | Writer Identification Loss (IDL) | Writer Identification Loss (IDL) |
| Metrics | CER | CER, WER |
| Mục tiêu | Kiểm chứng writer adaptation và phân tích thành phần | Kiểm chứng writer adaptation và cải thiện kiến trúc HTR |

Điểm quan trọng là FAST không phải một kiến trúc nhận dạng cố định. Phương pháp chính là bổ sung **Style Extractor Network (SEN)** vào một mô hình nhận dạng độc lập với người viết (*writer-independent recognizer*\).

Hai nhánh thí nghiệm sử dụng backbone và SEN khác nhau. Vì vậy, không nên lấy toàn bộ siêu tham số của CASIA áp dụng nguyên xi cho IAM.

## 2\. Dataset được sử dụng

### 2.1. CASIA-HWDB - Tiếng Trung

Nguồn: Section 4.1, Table 2, trang 48.

Tác giả kết hợp hai nhóm dữ liệu: ảnh ký tự viết tay riêng lẻ và ảnh dòng văn bản viết tay.

| Dataset | Số người viết | Số dòng | Số ký tự / số lớp |
|--------|--------|--------|--------|
| HWDB1.0 | 420 | - | 1,680,258 / 3,866 |
| HWDB1.1 | 300 | - | 1,172,907 / 3,755 |
| HWDB1.2 | 300 | - | 1,041,970 / 3,319 |
| HWDB2.0 | 419 | 20,495 | 538,868 / 1,222 |
| HWDB2.1 | 300 | 17,292 | 429,553 / 2,310 |
| HWDB2.2 | 300 | 14,443 | 380,993 / 1,331 |

**Cách sử dụng dữ liệu\:**

- Training: HWDB1.0-1.2 và các training set thuộc HWDB2.0-2.2.
- Evaluation: ICDAR2013 Competition Set, gồm **3.432 dòng**, được viết bởi **60 người không tham gia training**\.
- Tổng số lớp ký tự mà hệ thống nhận dạng sử dụng: **7.360**, bao gồm chữ Hán, ký hiệu và lớp garbage.
- Các dataset ký tự riêng lẻ và dòng văn bản có người viết trùng nhau, vì vậy không được cộng các số lượng người viết trong bảng để suy ra tổng số người viết độc lập.

Riêng trong quá trình pretrain SEN, tác giả lấy 3.800.000 ảnh training và 132.197 ảnh development, đồng thời xem writer ID của ảnh ký tự và ảnh dòng văn bản là các định danh khác nhau.

### 2.2. IAM - Tiếng Anh

Nguồn: Section 4.1, Table 3, trang 48.

| Partition | Text lines | Writers |
|--------|--------|--------|
| Train | 6,161 | 283 |
| Validation1 | 900 | 46 |
| Validation2 | 940 | 43 |
| Test | 1,861 | 128 |
| **Total** | **9,862** | **500** |

**Đặc điểm quan trọng\:** Người viết không trùng nhau giữa các partition. Đây là cách chia phù hợp để đánh giá khả năng tổng quát hóa của mô hình đối với chữ viết tay của người chưa xuất hiện khi huấn luyện.

Tác giả sử dụng\:

- **Train\:** Huấn luyện backbone và SEN.
- **Validation1\:** Chọn backbone tốt nhất để kiểm tra và tiếp tục joint training.
- **500 mẫu tách từ training\:** Làm tập kiểm tra riêng khi pretrain SEN nhận dạng writer ID.
- **Test\:** Báo cáo kết quả cuối cùng.

Bài báo có công bố Validation2 nhưng không mô tả rõ cách sử dụng partition này trong quy trình thực nghiệm. Đây là một chi tiết cần giữ nguyên trạng thái *chưa xác định* khi dựng lại protocol.

## 3\. Metrics đánh giá

Nguồn: Section 4.1, Equation (23), trang 48 và Table 6, trang 51.

Bài báo sử dụng hai chỉ số lỗi nhận dạng chuỗi.

**Character Error Rate (CER)**

$$
CER=\frac{S_c+I_c+D_c}{N_c}\times100\%
$$

**Word Error Rate (WER)**

$$
WER=\frac{S_w+I_w+D_w}{N_w}\times100\%
$$

Trong đó\:

- $S$\: Số lỗi thay thế (substitution).
- $I$\: Số lỗi chèn (insertion).
- $D$\: Số lỗi xóa (deletion).
- $N$\: Tổng số ký tự hoặc từ trong ground truth tương ứng.

Đây là các phép đo dựa trên khoảng cách chỉnh sửa (Levenshtein distance). Giá trị càng thấp càng tốt.

Tác giả báo cáo CER cho CASIA và cả CER lẫn WER cho IAM. **Không sử dụng Accuracy, Precision, Recall hay F1 làm metrics chính** trong các bảng kết quả này.

Một điều kiện quan trọng khi reproduce là thống nhất cách chuẩn hóa chuỗi dự đoán và nhãn, đặc biệt đối với IAM: khoảng trắng, chữ hoa/thường, dấu câu và cách tách từ có thể ảnh hưởng trực tiếp đến CER/WER.

## 4\. Quy trình huấn luyện FAST

Nguồn: Section 3, Algorithm 1-2, trang 45 và Figure 5, trang 47.

FAST sử dụng quy trình gồm ba giai đoạn huấn luyện và một giai đoạn inference.

**Stage 1 - Pretrain Backbone (WINN)**

Huấn luyện mô hình nhận dạng chữ viết tay độc lập với người viết

**Stage 2 - Pretrain SEN**

Huấn luyện mạng trích xuất phong cách bằng Writer Identification Loss

**Stage 3 - Joint Training (WDNN)**

Kết hợp Backbone + SEN + Transformation + Adaptation Layers

CASIA: đóng băng backbone, cập nhật các module bổ sung

**Inference - Fast Writer Adaptation**

Input image → SEN trích xuất style → Backbone nhận dạng với thông tin style

Ở inference, SEN lấy thông tin phong cách ngay từ dòng chữ đầu vào. Không cần ground-truth transcript hay tối ưu lại một writer code cho người viết mới. Tuy nhiên, SEN đã được huấn luyện có giám sát bằng writer ID trước đó.

Đây là đặc điểm chính tạo nên tính chất *fast adaptation* của phương pháp.

---

## 5\. Cấu hình thí nghiệm CASIA (HCTR)

Nguồn: Section 4.2 và Table 4, trang 48-49.

### 5.1. Backbone - CNN-PHMM

Tác giả kế thừa hệ thống CNN-PHMM từ công trình trước đó\:

*Writer-aware CNN for parsimonious HMM-based offline handwritten Chinese text recognition* $Wang, Du &amp; Wang, 2020).

[![手写中文文本识别：一种无需切分标注的方法-轻识](https://images.openai.com/static-rsc-4/LwfbPInuRCmEqSDop6KBhy21xx_wDZroHmBl3_D4aRmvo1pkK094VOmNQXQye98OCisUY-CPXfWacB9ojyYkVJPJwK2EYcFDTFXswTS2KAe1XvSYMHWGjFKQLsFZK1BF5IqDR3RC_DWJfoVpZgr1r61yImFk3ZgdfYEJUaa1imMpejmwxrrOgxSfrR6mqbae?purpose=fullsize)](https://www.qinglite.cn/doc/43886478271a7c45c)

Backbone sử dụng DCNN phân loại các tied HMM states từ ảnh frame-level. Mỗi ký tự có trung bình ba tied states.

Figure 4, trang 47: sơ đồ CNN-PHMM cho HCTR

| Thành phần | Cấu hình |
|--------|--------|
| Input gốc | 40 × 40 pixels |
| Input sau thêm margin | 48 × 48 pixels |
| Kiểu input | Frame-level grayscale image |
| Số lớp ký tự | 7,360 |
| Trung bình tied states/ký tự | 3 |
| Output DCNN | 22,080 nodes |
| Recognition loss | HMM-based loss |
| Language model | Không sử dụng |
| Lexicon | Không sử dụng |
| Pretraining backbone | Kế thừa từ Wang et al. (2020) |

Kiến trúc CNN trong Figure 4 có các tầng convolution và max pooling, sau đó là FC 22.080 nodes. Tác giả không trình bày lại đầy đủ siêu tham số huấn luyện backbone trong FAST mà viện dẫn phương pháp của công trình năm 2020.

Để reproduce chính xác thí nghiệm CASIA, cần tham chiếu cả công trình đó, đặc biệt ở khâu tạo tied-state labels và huấn luyện PHMM.

### 5.2. Style Extractor Network (SEN) trên CASIA

Đây là phần tác giả công bố cấu trúc khá chi tiết trong Table 4.

**CNN encoder**

| Layer | Output channels | Kernel | Stride | Padding |
|--------|--------|--------|--------|--------|
| Input | 1 | - | - | - |
| Conv1 | 50 | 3 × 3 | 1 | 0 |
| MaxPool1 | 50 | 3 × 3 | 2 | Không ghi |
| Conv2 | 100 | 3 × 3 | 1 | 1 |
| MaxPool2 | 100 | 3 × 3 | 2 | Không ghi |
| Conv3 | 150 | 3 × 3 | 1 | 1 |
| MaxPool3 | 150 | 3 × 3 | 2 | Không ghi |
| Conv4 | 200 | 3 × 3 | 1 | 1 |
| MaxPool4 | 200 | 3 × 3 | 2 | Không ghi |
| Conv5 | 250 | 1 × 1 | 1 | 0 |

Các kích thước đầu ra mà Table 4 công bố sau mỗi Conv lần lượt là\:

`[50,46,46] → [100,22,22] → [150,10,10] → [200,4,4] → [250,1,1]`

**Recurrent encoder và classifier**

| Thành phần | Cấu hình |
|--------|--------|
| RNN | GRU |
| GRU input dimension | 250 |
| GRU hidden dimension | 200 |
| GRU layers | Sơ đồ thể hiện một tầng |
| Global pooling | Mean pooling theo thời gian |
| Style embedding | 200 chiều |
| Writer classifier | Fully Connected 200 → 1,836 |
| Classification loss | Writer Identification Loss |

Lưu ý: Table 4 ghi các ma trận \(W,U$ của GRU đều có dạng `250 × 200`\. Kích thước này không nhất quán với phép nhân trạng thái ẩn của GRU thông thường khi hidden size là 200. Vì vậy cần kiểm tra implementation thay vì sao chép các kích thước ma trận theo nghĩa đen.

### 5.3. Hyperparameters - Pretrain SEN

Nguồn: trang 49.

| Hyperparameter | Giá trị |
|--------|--------|
| Training samples | 3,800,000 images |
| Development samples | 132,197 images |
| Writer ID classes | 1,836 |
| Optimizer | SGD |
| Initial learning rate | 0.1 |
| Momentum | 0.9 |
| Weight decay | $10^{-4}$ |
| LR multiplier | 0.92 |
| LR update interval | Mỗi 4 triệu steps (theo cách ghi của bài) |
| Loss | Writer Identification Loss (IDL) |
| Stopping criterion | Development IDL loss không còn thay đổi đáng kể |
| Batch size | Không công bố |
| Epochs | Không công bố |

Công thức loss\:

$$
\mathcal L_{\mathrm{SEN}}
=-\sum_u\log P(ID_u\mid X_u;\Gamma)
$$

Trong đó $X_u$ là ảnh đầu vào và $ID_u$ là định danh người viết tương ứng.

**Điểm cần chú ý\:** Bài báo không định nghĩa rõ một *step* trong lịch điều chỉnh learning rate ứng với một mini-batch, sample hay đơn vị đếm khác. Vì vậy con số 4 triệu không nên tự động biến thành `scheduler.step_size=4000000` mà chưa kiểm tra code.

### 5.4. Hyperparameters - Joint Training

Sau khi backbone và SEN được pretrain riêng, tác giả kết hợp chúng để tạo writer-dependent recognition network.

| Hyperparameter | Giá trị công bố |
|--------|--------|
| Initial learning rate | 0.001 |
| Optimizer | SGD |
| Momentum | 0.9 |
| Weight decay | **0.5 (theo văn bản)** |
| Backbone | Frozen |
| SEN | Trainable |
| Transformation layers | Trainable |
| Adaptation layers | Trainable |
| SEN writer classifier | Loại bỏ sau pretraining |
| Joint training epochs | 2 epochs cho kết quả CER cuối cùng 8.51% |
| Batch size | Không công bố |

Có một điểm bất thường: tác giả ghi rõ `weight decay = 0.5` ở joint training, dù ở pretraining SEN là $10^{-4}$, đồng thời viết rằng các thông số SGD khác giữ nguyên. Đây có thể là lỗi trình bày, nhưng **chưa có đủ căn cứ để khẳng định giá trị đúng**\. Khi reproduce, cần đánh dấu tham số này để xác minh.

### 5.5. Cách kết hợp Global và Local Writing Style

Nguồn: Equations (14)-(20), trang 47-48.

SEN tạo hai loại đặc trưng\:

**Global style\:** trung bình các hidden states từ GRU.

$$
\bar h=\frac{1}{T}\sum_{t=1}^{T}h_t
$$

**Local style\:** hidden states ở vị trí hiện tại và các vị trí lân cận, với phạm vi được điều khiển bởi $\tau$\.

Tác giả khảo sát ba phương án\:

| Phương án | Cách hoạt động |
|--------|--------|
| Without G | Không sử dụng global style |
| Connection 1 | Nối global và local style trước, sau đó đưa qua transformation |
| Connection 2 | Biến đổi global và local style độc lập, sau đó nối lại |

Tại adaptation layer, style được chiếu về số chiều bằng số kênh CNN, rồi cộng vào feature map như một bias bổ sung.

Điều này có nghĩa FAST trên CASIA không đơn thuần nối style embedding vào lớp output. Thông tin style được đưa vào các lớp trung gian của recognizer.

## 6\. Các thí nghiệm và kết quả trên CASIA

### Experiment 1 - Ablation về Global/Local Style và $\tau$

Nguồn: Section 4.2.1, Table 5, trang 49.

Mục tiêu là xác định tác động của global style, phương pháp kết hợp đặc trưng và số lượng frame lân cận được sử dụng.

| $\tau$ | Without G | Connection 1 | Connection 2 |
|--------|--------|--------|--------|
| 0 | 9.10 | 8.86 | 9.22 |
| 1 | 9.05 | 8.83 | 8.88 |
| 2 | 8.97 | 8.80 | 8.73 |
| 3 | 8.94 | 8.83 | **8.71** |

CER (%), càng thấp càng tốt. Baseline không có adaptation: 9.17%.

**Kết quả\:** Trong các cấu hình của Table 5, Connection 2 với $\tau=3$ tốt nhất (CER 8.71%). Khi tăng joint training lên 2 epochs, tác giả thu được CER cuối cùng **8.51%**\.

Cần lưu ý Connection 2 ở $\tau=0$ thực tế kém hơn baseline; phương án này không tốt hơn trong mọi trường hợp.

### Experiment 2 - Trực quan hóa Style Representation

Nguồn: Figure 7 và Figure 8, trang 50-51.

Tác giả sử dụng t-SNE để chiếu các style embedding từ SEN xuống không gian hai chiều, sau đó quan sát sự phân bố của các mẫu thuộc các người viết khác nhau.

Kết quả cho thấy nhiều embedding từ cùng người viết tập trung thành cụm, trong khi các kiểu chữ khác nhau thường nằm xa nhau. Tác giả còn phân tích trường hợp writer số 1, 6 và 7 để minh họa rằng embedding phản ánh sự tương đồng về phong cách, không chỉ nội dung văn bản.

**Thiết lập được công bố\:** sử dụng output style representation của SEN và t-SNE 2D.

**Không được công bố\:** t-SNE perplexity, learning rate, số lần lặp, seed và số mẫu cụ thể của từng người viết.

Đây là thí nghiệm định tính, không có một metric định lượng về chất lượng phân cụm được báo cáo.

### Experiment 3 - FAST so với Writer Code Adaptation

Nguồn: Section 4.2.2, Figure 9, trang 50-51.

Tác giả so sánh FAST với phương pháp writer code-based adaptation từ Wang et al. (2020).

| Phương pháp | Adaptation data | CER |
|--------|--------|--------|
| Writer-independent baseline | Không adaptation | 9.17% |
| Writer code-based | 1 dòng | 9.53% |
| **FAST** | **1 dòng đầu vào** | **8.51%** |
| Writer code-based | 40 dòng | Xấp xỉ FAST |

Với writer code-based adaptation, các code được khởi tạo ngẫu nhiên rồi tối ưu bằng backpropagation, sử dụng kết quả nhận dạng từ lượt decoding trước. Vì thế phương pháp này cần thêm dữ liệu và lượt xử lý.

FAST sử dụng style được trích xuất trực tiếp từ ảnh đầu vào, không yêu cầu quy trình tối ưu writer code nhiều lượt.

Đây là kết quả chứng minh luận điểm quan trọng nhất của bài báo: FAST đạt kết quả tốt với lượng dữ liệu thích nghi rất nhỏ, đặc biệt khi so với phương pháp writer code-based trong điều kiện một dòng.

Với CASIA, các kết quả chính cần reproduce là Table 5 và kết quả CER 8.51% ở Section 4.2.1. Figure 7-9 là những thí nghiệm phân tích bổ sung.

---

## 7\. Cấu hình thí nghiệm IAM (HETR)

Nguồn: Section 4.3, trang 50-51.

Đây là nhánh thí nghiệm có giá trị thực tiễn lớn cho việc reproduce bởi repository chính thức có mã nguồn huấn luyện liên quan đến IAM.

### 7.1. Backbone - CNN-BiLSTM-CTC

Tác giả xây dựng backbone nhận dạng chữ viết tay bằng CTC, kết hợp các thành phần\:

- CNN encoder gồm bốn blocks, có residual connections.
- Hybrid Attention Module (HAM), kết hợp PFM và SEB.
- Hai tầng Bidirectional LSTM.
- Kết nối giữa visual features và context features.
- Fully Connected classifier với CTC loss.

Figure 4, trang 47 thể hiện các mức số kênh chính lần lượt là 32, 64, 128, 256 và 512. Hai tầng BiLSTM được ghi là `BLSTM-512`\.

HAM gồm hai cơ chế chú ý: Parameter-Free Attention Module (PFM) và Squeeze-and-Excitation Block (SEB), theo Figure 3.

### 7.2. Input và Data Augmentation

| Thành phần | Cấu hình trong bài |
|--------|--------|
| Input | Complete text-line image |
| Image height | 124 pixels |
| Image width | 1,751 pixels |
| Output | Character sequence |
| Loss | CTC |
| Augmentation 1 | Random rotation |
| Rotation values | `[-0.5, -0.3, -0.1, 0.1, 0.3, 0.5]` |
| Augmentation 2 | Random cutting |
| Cutting values | `[-0.5, -0.3, -0.1, 0.3, 0.5]` |

Đây là các tập giá trị được chép theo nguyên văn Section 4.3. Tuy nhiên, tác giả không giải thích rõ đơn vị góc xoay, cách thực hiện cutting hay cách chuẩn hóa ảnh về kích thước được nêu.

Vì vậy, khi reproduce không nên tự diễn giải các giá trị đó thành đơn vị độ, radian hoặc tỷ lệ cắt mà không xác minh implementation.

### 7.3. Hyperparameters - Pretrain Backbone

| Hyperparameter | Giá trị |
|--------|--------|
| Dataset | IAM Train |
| Batch size | **20** |
| Optimizer | **RMSProp** |
| Initial learning rate | **0.0005** |
| Training epochs | **400** |
| Loss | CTC |
| Model selection | Validation1 |
| Weight decay | Không công bố |
| LR scheduler | Không công bố |
| Random seed | Không công bố |
| Gradient clipping | Không công bố |

Đây là cấu hình huấn luyện backbone được công bố trực tiếp trong bài báo.

### 7.4. Style Extractor Network - IAM

Không giống CASIA, SEN ở IAM được xây dựng bằng CNN và BiLSTM.

**Input: Handwritten Text Line Image**

**CNN Encoder - 4 Blocks**

**Single Bidirectional LSTM**

**Fully Connected → Writer ID**

Mỗi CNN block của SEN có một convolution layer. Kích thước kernel, stride, padding và hidden dimension của BiLSTM không được nêu chi tiết trong Section 4.3.

### 7.5. Hyperparameters - Pretrain SEN

| Hyperparameter | Giá trị |
|--------|--------|
| Dataset | IAM Train |
| Validation cho SEN | 500 mẫu được tách từ Train |
| Optimizer | **RMSProp** |
| Initial learning rate | **0.0005** |
| Batch size | **64** |
| Training epochs | **400** |
| Loss | Writer Identification Loss |
| Model selection | Best model theo tập kiểm tra 500 mẫu |
| Weight decay | Không công bố |
| LR scheduler | Không công bố |

Tập kiểm tra SEN được lấy từ training vì những người viết của IAM Train và các tập Validation khác nhau. Một mô hình writer-ID classifier được huấn luyện trên ID của Train không thể trực tiếp đánh giá accuracy theo cùng hệ lớp ID trên Validation1 với các writer hoàn toàn chưa xuất hiện.

### 7.6. Joint Training - IAM

Sau khi hoàn thành hai giai đoạn pretraining, tác giả ghép SEN vào recognition network để thực hiện FAST.

Bài báo chỉ nói giai đoạn joint training sử dụng chiến lược tương tự như huấn luyện recognition network. Tác giả **không đưa một bảng cấu hình joint training riêng cho IAM**\.

Do đó có thể xác định được quy trình kết hợp mô hình, nhưng chưa thể khẳng định chính xác batch size, số epochs, learning rate hay scheduler ở joint training chỉ từ nội dung bài báo.

---

## 8\. Các thí nghiệm và kết quả trên IAM

Nguồn: Table 6, trang 51.

Tác giả thực hiện thí nghiệm bổ sung từng thành phần của mô hình.

| Model | Validation CER | Validation WER | Test CER | Test WER |
|--------|--------|--------|--------|--------|
| Baseline | 5.29 | 19.83 | 6.39 | 22.03 |
| \+ HAM | 4.72 | 18.02 | 5.64 | 20.39 |
| \+ HAM + Vis | 4.58 | 17.40 | 5.50 | 19.50 |
| **\+ HAM + Vis + SEN** | **4.40** | **16.60** | **5.30** | **18.50** |

Tất cả giá trị đều là phần trăm (%). Vis là bước kết hợp visual features và context features.

### Ý nghĩa các cấu hình

**Baseline\:** Mô hình nhận dạng CNN-BiLSTM-CTC cơ bản, chưa bổ sung các thành phần cải tiến.

**Baseline + HAM\:** Kiểm tra đóng góp riêng của cơ chế hybrid attention.

**Baseline + HAM + Vis\:** Kiểm tra việc bổ sung visual features vào các context features của BiLSTM.

**Baseline + HAM + Vis + SEN\:** Kiểm tra đóng góp cuối cùng của FAST, khi bổ sung thông tin phong cách người viết.

Test CER - Full FAST

# 5.30%

1.09 điểm phần trăm

So với Baseline 6.39%

Test WER - Full FAST

# 18.50%

3.53 điểm phần trăm

So với Baseline 22.03%

Riêng đóng góp của SEN, khi giữ HAM và Vis, là giảm Test CER từ 5.50 xuống 5.30 và Test WER từ 19.50 xuống 18.50.

Đây là **bốn cấu hình tối thiểu cần tái hiện** nếu muốn kiểm chứng thí nghiệm ablation của bài báo trên IAM.

## 9\. Những thông tin còn thiếu hoặc cần xác minh để reproduce chính xác

Dù bài báo công bố nhiều cấu hình, vẫn còn một số điểm không đủ rõ để khôi phục chính xác toàn bộ môi trường thí nghiệm.

| Hạng mục | Tình trạng | Vấn đề cần xử lý |
|--------|--------|--------|
| CASIA backbone training | Một phần | Dựa vào công trình Wang et al. (2020) |
| CASIA SEN architecture | Khá đầy đủ | Cần kiểm tra kích thước ma trận GRU |
| CASIA SEN batch size | Thiếu | Không được công bố |
| CASIA joint weight decay | Bất thường | Bài ghi `0.5`, cần kiểm tra |
| IAM image normalization | Thiếu | Chưa rõ resize, padding, scaling |
| IAM augmentation | Một phần | Thiếu đơn vị và chi tiết thao tác |
| IAM backbone architecture | Khá đầy đủ | Cần đối chiếu Figure 4 với code |
| IAM backbone training | Khá đầy đủ | Thiếu scheduler và một số optimizer settings |
| IAM SEN training | Khá đầy đủ | Thiếu chi tiết một số tầng |
| IAM joint training | Một phần | Chưa xác định chính xác epochs và learning rate |
| IAM Validation metric | Một phần | Table 6 không nêu rõ partition nào được dùng để báo cáo |
| Random seed | Thiếu | Không công bố |
| Hardware | Thiếu | Không công bố GPU/CPU |
| Dependencies | Một phần | Có PyTorch và Kaldi, không nêu versions |

Hai điểm bổ sung đáng chú ý\:

**Thứ nhất**, Figure 4 thể hiện `FC-22080` ở cả nhánh HCTR và nhánh HETR. Con số 22.080 có cơ sở đối với HCTR, nhưng không phù hợp với một CTC classifier nhận dạng ký tự tiếng Anh thông thường. Không nên mặc định sử dụng 22.080 output nodes cho IAM.

**Thứ hai**, phần mô tả joint optimization có những chỗ ghi tập tham số được cập nhật chưa hoàn toàn nhất quán. Đối với CASIA, phần mô tả thí nghiệm khẳng định backbone bị đóng băng. Nhưng không nên tự động áp dụng tất cả chi tiết này cho IAM khi tác giả chưa nêu riêng.

## 10\. Hướng reproduce phù hợp nhất: IAM

Tôi đề xuất ưu tiên IAM, vì repository chính thức của tác giả công bố một phần implementation cho nhánh HETR và có ba script tương ứng với ba giai đoạn huấn luyện. \[[GitHub - Wukong90/Fast-Writer-Adaptation: Fast Writer Adaptation with Style Extractor Network for Handwritten Text Recognition](https://github.com/Wukong90/Fast-Writer-Adaptation?utm_source=chatgpt.com)\]

**Stage 1: Backbone**

[train\_CTC\_HAM\_Vis\_Contex.py](https://github.com/Wukong90/Fast-Writer-Adaptation/blob/main/train_CTC_HAM_Vis_Contex.py?utm_source=chatgpt.com)

Huấn luyện recognizer với HAM và kết hợp visual/context features.

---

**Stage 2: Style Extractor**

[train\_WID.py](https://github.com/Wukong90/Fast-Writer-Adaptation/blob/main/train_WID.py?utm_source=chatgpt.com)

Pretrain SEN với writer identification objective.

---

**Stage 3: FAST Adaptation**

[train\_FWA.py](https://github.com/Wukong90/Fast-Writer-Adaptation/blob/main/train_FWA.py?utm_source=chatgpt.com)

Kết hợp pretrained recognizer và SEN để thực hiện writer adaptation.

---

**Evaluation**

[test.py](https://github.com/Wukong90/Fast-Writer-Adaptation/blob/main/test.py?utm_source=chatgpt.com)

Script kiểm thử được cung cấp trong repository.

Đây là các file do README của repository liệt kê. Tôi đã xác minh sự hiện diện của chúng, nhưng chưa xác minh toàn bộ giá trị cấu hình bên trong mã nguồn. Vì vậy, chưa thể coi chúng là bằng chứng cho những tham số không được công bố trong bài.

### Cấu hình IAM có thể trích xuất trực tiếp từ paper

Dưới đây là bản YAML mô tả các thông số đã xác định, với `null` dành cho các thông số chưa đủ thông tin.

```yaml

experiment: FAST_IAM
dataset:
  name: IAM
  train_lines: 6161
  validation1_lines: 900
  validation2_lines: 940
  test_lines: 1861

input:
  height: 124
  width: 1751
  # Exact resizing/padding unspecified

backbone:
  architecture: CNN_BiLSTM_CTC
  cnn_blocks: 4
  bilstm_layers: 2
  attention: HAM
  visual_context_fusion: true
  optimizer: RMSprop
  learning_rate: 0.0005
  batch_size: 20
  epochs: 400
  loss: CTC
  model_selection: validation1

sen:
  architecture: CNN_BiLSTM
  cnn_blocks: 4
  channels: [16, 32, 64, 128]
  bilstm_layers: 1
  optimizer: RMSprop
  learning_rate: 0.0005
  batch_size: 64
  epochs: 400
  loss: writer_identification
  verification_samples: 500

joint_training:
  strategy: similar_to_backbone
  learning_rate: null
  batch_size: null
  epochs: null
  backbone_frozen: null

evaluation:
  metrics: [CER, WER]
  language_model: false
  lexicon: false

reproducibility:
  random_seed: null
  pytorch_version: null
  gpu: null
```

`null` không có nghĩa là tham số không được sử dụng. Nó chỉ thể hiện rằng bài báo chưa cung cấp đủ thông tin để xác định giá trị.

### Thứ tự reproduce tôi đề xuất

1. **Reproduce baseline IAM trước\:** chạy recognizer CNN-BiLSTM-CTC và so sánh với Test CER 6.39%, WER 22.03%.
2. **Bổ sung HAM và Vis\:** tái hiện hai cấu hình trung gian của Table 6 để kiểm tra backbone.
3. **Pretrain SEN\:** sử dụng writer ID classification, kiểm tra writer identification loss và trực quan hóa style embedding nếu cần.
4. **Joint training FAST\:** tích hợp SEN vào backbone rồi đánh giá trên cùng IAM Test.
5. **Báo cáo sai khác\:** so sánh CER/WER với paper, ghi rõ mọi điều chỉnh về tiền xử lý, phần cứng, epochs hoặc tham số chưa xác định.

## 11\. Nên tập trung reproduce thí nghiệm nào?

Nếu mục tiêu là kiểm chứng đóng góp khoa học cốt lõi của FAST, tôi đề xuất **reproduce Table 6 trên IAM**, đặc biệt là sự khác biệt giữa `+HAM +Vis` và `+HAM +Vis +SEN`\.

Đây là phép so sánh trực tiếp nhất để xác định SEN có thực sự cải thiện khả năng nhận dạng hay không, khi giữ các thành phần khác cố định.

Mục tiêu reproduce chính

Không có SEN

# 5.50%

Test CER

Có SEN

# 5.30%

Test CER

---

## 19.50%

Test WER không SEN

## 18.50%

Test WER có SEN

Ngoài ra, nếu công việc này phục vụ Lab 03, tài liệu yêu cầu reproduce ít nhất một kết quả thí nghiệm quan trọng hoặc một phép đánh giá tương đương, đồng thời **bắt buộc đánh giá trên một dataset khác dataset gốc**\. Như vậy, reproduce trên IAM là bước xác minh phương pháp, còn đánh giá FAST trên dataset chữ viết tay mới sẽ là một phần thí nghiệm riêng, không được so sánh trực tiếp như cùng protocol. fileciteturn0file2L133-L143

**Kết luận\:** Bài FAST cung cấp đủ thông tin để tái dựng cấu trúc thí nghiệm, phần lớn cấu hình pretraining và các kết quả mục tiêu. Nhưng để đạt mức *faithful reproduction*, bước quan trọng tiếp theo là đối chiếu từng script trong repository chính thức, đặc biệt ở data preprocessing, kiến trúc output của IAM, optimizer settings và joint training. Đây là các phần mà riêng nội dung bài báo chưa mô tả đủ chi tiết.



---
Powered by [ChatGPT Exporter](https://www.chatgptexporter.com)
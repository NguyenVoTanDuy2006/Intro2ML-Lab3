# Feature Specification: Tái lập FAST tiếng Trung trên CASIA-HWDB

- **Feature:** Chinese Handwritten Text Recognition (HCTR) — FAST Writer Adaptation
- **Version:** 1.2
- **Created:** 2026-11-24
- **Status:** Source audit and implementation defaults recorded for M0–M7. Validate the defaults on the pilot before full training.
- **Context:** Lab 03 — reproduce nhánh tiếng Trung của Wang & Du (2022), sử dụng backbone CNN–PHMM kế thừa Wang et al. (2020).

## 1. Mục tiêu và phạm vi

### 1.1. Mục tiêu

Tái xây dựng pipeline từ dữ liệu CASIA gốc đến kết quả nhận dạng dòng chữ tiếng Trung, gồm GMM–HMM, PHMM, CNN–PHMM writer-independent, SEN độc lập, FAST với ba phương pháp style fusion và bốn giá trị local context `tau`. Đánh giá bằng CER trên ICDAR 2013 Offline Text, không dùng language model học từ corpus.

### 1.2. Scope

- **P1 (bắt buộc):** Dataset, preprocessing, GMM–HMM, PHMM/state tying, alignment, decoder, CNN–PHMM baseline, SEN pretraining, FAST Connection 2 với `tau=3` và extended training.
- **P2 (ablation mục tiêu):** Đủ 12 cấu hình Table 5, trực quan hóa style embedding (Fig. 7–8), báo cáo so sánh.
- **P3 (mở rộng):** WCNN–PHMM writer-code adaptation và đối chiếu Fig. 9 nếu đủ tài nguyên. Đây là pipeline đối chứng riêng, không phải điều kiện để chạy Table 5.
- **Ngoài phạm vi:** IAM, CRNN–CTC, HAM, Visual/Context Fusion, FragNet, GR-RNN, Vietnamese HTR, paragraph-level recognition và cải tiến kiến trúc. Đánh giá trên dataset mới theo Lab 03 thuộc milestone tiếp theo; spec này không tuyên bố hoàn thành toàn bộ Lab 03.

### 1.3. Nguyên tắc nguồn tham số

| Tag | Ý nghĩa |
|---|---|
| P1 | FAST 2022, thông số công bố trực tiếp |
| P2 | Writer-aware CNN–PHMM 2020, thông số kế thừa |
| P3 | Hybrid NN–HMM 2018, thông số kế thừa |
| P4 | Parsimonious HMMs 2018, thông số kế thừa |
| P5–P10 | Các nguồn gốc bổ sung trong Section 15. Chỉ kế thừa những chi tiết có bằng chứng áp dụng hoặc ghi là lựa chọn R |
| D | Suy ra từ công thức, hình vẽ hoặc tensor shape |
| R | Reproduction choice — cấu hình đã chọn cho lần tái lập, không phải thông số gốc |
| U | Unresolved — cần audit hoặc kiểm chứng, không được tự giả định đã biết |

Ưu tiên thông tin: paper FAST > paper trực tiếp kế thừa > nghiên cứu HCTR tiền nhiệm > toolkit tham khảo > lựa chọn R. Code HCTR gốc hoặc bằng chứng đáng tin cậy hơn có thể giải quyết mục U và điều chỉnh mục R qua audit; không âm thầm đổi config. Repo công khai FAST hướng dẫn IAM; không giả định script IAM là implementation HCTR. Agent MUST lưu `value`, `source`, `status`, đơn vị và lý do đối với từng lựa chọn có ảnh hưởng đến kết quả. Mọi thay đổi sau khi chốt phải có diff và rationale.

### 1.4. Nội dung bổ sung trong v1.1

| Phần | Thông tin đã bổ sung |
|---|---|
| Dữ liệu (§3) | Vocabulary gồm 7.356 lớp ký tự/ký hiệu và 4 lớp garbage. Giải thích 1.836 writer ID từ 1.020 người viết ký tự rời và 816 người viết dòng train. Ghi chênh lệch 4.719 dòng giữa thống kê CASIA và số dòng suy ra từ FAST nếu dùng toàn bộ ảnh ký tự rời. Bổ sung quy ước đọc GNT/DGRL và thống kê ICDAR 2013. |
| M0 (§4–5.1) | Bổ sung cách phân rã gradient thành 8 hướng, công thức Gaussian tại các điểm lấy mẫu, topology HMM và quy trình Baum–Welch. Việc dùng `λ=8` px cho frame offline là R. |
| M1–M2 (§5.2–6) | Bổ sung thống kê đầu vào, công thức likelihood, cách split/merge state cùng vị trí và thứ tự train GMM–PHMM rồi tạo nhãn frame bằng Viterbi. Ghi rõ nguồn lịch SGD, padding và dữ liệu căn chỉnh. |
| M3 (§7) | Chép lại cấu trúc toán của GRU theo FAST Eqs. 10–13 và suy ra shape ma trận. Chọn phương trình trong paper làm mặc định, giữ `nn.GRU` làm phương án R. |
| M4–M6 (§8–9) | Làm rõ cách ghép local/global style, cộng bias theo kênh, cố định recognizer khi joint training và cách tính CER. Số lượng/vị trí adapter, cách lấy đủ cửa sổ local và xử lý ở biên là lựa chọn R. |
| M7 (§10) | Bổ sung cấu hình writer code 200D, năm projection, lịch SGD, quy trình thích nghi bằng nhãn state dự đoán và các giá trị CER in trong Fig. 9. |

§14 ghi các mục R và U cần theo dõi trước khi chạy đầy đủ. §15 ghi quan hệ trích dẫn của từng nhóm nguồn.

### 1.5. Cấu hình triển khai bổ sung trong v1.2

§4 chốt centerline, Hanning và quy tắc cắt frame. §5 chốt đồ thị bốn lớp garbage, cách khởi tạo GMM và ngân sách state tying. §8–10 ghi lý do chọn cấu hình FAST, quy tắc xuất ký tự của decoder và giao thức M7. Các giá trị mới là lựa chọn cho bản tái lập (R). §14 ghi những chi tiết của thí nghiệm gốc còn chưa xác minh và các điều kiện cần kiểm tra trên dữ liệu thật.

## 2. User Scenarios & Testing

### US-01 — Chuẩn bị dữ liệu và PHMM (P1)

Given dữ liệu CASIA và manifest hợp lệ, When chạy pipeline preprocessing, GMM–HMM và state tying, Then sinh được chuỗi feature 50D, ảnh frame 48×48, state mapping, priors và alignment tương ứng.

**Independent test:** Chạy trên subset nhỏ có vocabulary riêng; kiểm tra likelihood hữu hạn, state graph hợp lệ, alignment đủ frame, decoder phục hồi được đường đi synthetic. Subset test không được coi là kết quả 7.360 lớp.

### US-02 — Train CNN–PHMM writer-independent (P1)

Given state mapping 22.080 lớp và nhãn frame đã kiểm chứng, When train CNN theo cấu hình Section 6, Then lưu checkpoint, state logits và CER line-level trên ICDAR 2013 theo giao thức cuối.

**Independent test:** CNN forward/backward, shape `(B, 22080)`, overfit subset nhỏ, load/resume checkpoint, decode một số dòng bằng PHMM.

### US-03 — Train SEN độc lập (P1)

Given manifest character + line với writer mapping hợp lệ, When train SEN bằng IDL, Then lưu checkpoint theo dev IDL, writer classifier và interface trích xuất local/global style.

**Independent test:** SEN xử lý batch có độ dài chuỗi khác nhau; thay padding không đổi embedding ở eval mode; writer labels hợp lệ; holdout không cập nhật gradient.

### US-04 — Tái lập FAST và ablation (P1/P2)

Given cùng checkpoint baseline và SEN, When chọn `fusion_strategy` và `tau`, Then chỉ thay đổi kiến trúc fusion và local context, giữ giao thức train/eval cố định. Backbone weights/BN buffers không thay đổi; SEN và các layer bổ sung nhận gradient.

**Independent test:** Chạy đủ 12 forward/backward configs; thử zero adaptive bias cho output tương đương backbone; joint training pilot và resume đến epoch 2. Mỗi run có kết quả CER, số tham số và config riêng.

### US-05 — Đánh giá và báo cáo (P1/P2)

Given checkpoints và decoder đã cố định từ training/development, When đánh giá cuối, Then xuất Table 5 tái lập, CER từng cấu hình, chênh lệch với paper, ví dụ nhận dạng và phân tích giới hạn. Không chọn model/hyperparameter bằng test.

## 3. Dataset & split specification

Nguồn chính thức: <https://nlpr.ia.ac.cn/databases/handwriting/Download.html>.

| Dataset | Level | Partition cần tải/sử dụng |
|---|---|---|
| HWDB1.0 | Character (GNT) | Train part 1–3 và Test |
| HWDB1.1 | Character (GNT) | Train part 1–2 và Test |
| HWDB1.2 | Character (GNT) | Train part 1–2 và Test |
| HWDB2.0 | Text line/page (DGRL) | Train |
| HWDB2.1 | Text line/page (DGRL) | Train |
| HWDB2.2 | Text line/page (DGRL) | Train |
| ICDAR 2013 Offline Text | Text line | Final test |

Không cần OLHWDB, Feature Data trích xuất sẵn, HWDB2.x Test hoặc competition character data trong giao thức chính. Việc dùng cả partition Train/Test của HWDB1.x cho training là do giao thức 7.360 lớp (P2 §5.4); ICDAR2013 là tập đánh giá độc lập. Không gọi HWDB1.x Test là tập test của experiment này.

### 3.1. Target statistics

| Dataset | Writers (thống kê toàn bộ) | Lines | Character samples/occurrences |
|---|---:|---:|---:|
| HWDB1.0 | 420 | — | 1,680,258 |
| HWDB1.1 | 300 | — | 1,172,907 |
| HWDB1.2 | 300 | — | 1,041,970 |
| HWDB2.0 | 419 | 20,495 | 538,868 |
| HWDB2.1 | 300 | 17,292 | 429,553 |
| HWDB2.2 | 300 | 14,443 | 380,993 |

Nguồn: P1 Table 2. Các số HWDB2.x gồm cả Train/Test. Nghiên cứu của nhóm CASIA báo 41,781 dòng train và 10,449 dòng test cho HWDB2.x ([Yin et al., phần thí nghiệm](https://nlpr.ia.ac.cn/2013papers/gjkw/gk34.pdf)). SEN của FAST dùng 3,800,000 train + 132,197 dev = 3,932,197 ảnh (P1 §4.2). Nếu dùng đủ 3,895,135 ảnh ký tự rời, phần còn lại là 37,062 ảnh dòng (D), tức ít hơn 4,719 so với đếm train của CASIA. Kiểm đếm manifest, ghi rõ mọi lý do loại mẫu và báo sai lệch. ICDAR2013 Offline Text có 3,432 dòng, 60 người viết độc lập và 91,563 ký tự tham chiếu theo thống kê gốc (P1 §4.1, P9 Table 1).

Recognition vocabulary: 7,356 lexical classes (7,185 Chinese characters + 171 symbols, P8 §II-A) + 4 garbage classes (P2 §5.5) = 7,360 (D). Reconstruct the lexical inventory from the union of official HWDB1.0–1.2 GNT labels, including the source Train/Test partitions (P2 §5.4). Persist raw codes and the decoded class list. The two blank roles known from the 3,980-class predecessor are short gaps between characters and long blanks at line edges (P4 §IV, P5 §VI). The four exact garbage definitions and training-label generation in the authors' 7,360-class recipe remain U. Use §5.1.1 for the R implementation. CASIA reports 1,859 out-of-class occurrences across all HWDB2.x partitions (P8 offline format, Table 3). Audit raw garbage tags and decoded OOV separately against the GNT inventory.

SEN writer vocabulary: 1,836 classes, with character and line IDs separated (P1 §4.2). P8 official partitions imply 1,020 character writers and 816 line writers (336 + 240 + 240). The missing HWDB2.0 writer is in the source test partition. This explains the total (D). Derive `sen_writer_id` from `(canonical_writer_id, data_level)` and verify coverage from the archives. Original numeric IDs and the exact image selection for the published split remain U.

### 3.2. Data contracts

Manifest tối thiểu: `sample_id`, `source_dataset`, `source_partition`, `raw_file`, `image_path` hoặc record offset, `data_level`, `transcription`, `writer_id`, `canonical_writer_id`, `sen_writer_id`, `split`, `width`, `height`, `checksum` hoặc fingerprint, `status`, `exclusion_reason`.

Use P8 offline format Tables 2 and 4 for binary parsing. GNT files contain a sequence of size-prefixed character records from one writer. DGRL files contain one page, with GBK tags and a local bitmap for each annotated line. Use the header's code length and retain raw tags. A DGRL tag whose bytes are all `0xff` is marked garbage by CASIA. Its assignment to the four HMM classes is a separate rule. Raw pixel value 255 denotes background and 0–254 denotes foreground grayscale. Record file or page ID and line index so the same source line can be recovered. Keep the original decoded text alongside any normalized version.

Frame manifest: `sample_id`, `frame_idx`, `frame_coordinates`, `sequence_length`, `feature_ref`, `image_frame_ref`, `tied_state_id` (sau alignment), `alignment_version`. Character/line transcripts giữ Unicode đúng nguồn; ghi rõ encoding, normalization, cách xử lý ký hiệu và lỗi parser. Không drop ký tự hiếm, sửa ground truth hoặc bỏ ảnh lỗi mà không log.

### 3.3. Split và validation

- **Final protocol:** dùng tập training mô tả ở Section 3, test ICDAR2013 không dùng để fit PCA, state tying, train model, chọn checkpoint, tuning hoặc tạo writer mapping training.
- **SEN development (R):** lấy tất cả complete image hợp lệ từ pool đã định. Sắp `sample_id`, shuffle với seed 42 rồi lấy 132,197 ảnh dev, bỏ qua ứng viên nếu lấy nó sẽ khiến writer ID hết mẫu train. Giữ các ảnh còn lại cho train. Cách này dùng toàn bộ dữ liệu hợp lệ và giữ mọi ID trong dev có đại diện train. Nếu thiếu ảnh để đạt holdout hoặc tổng train khác 3.800.000, ghi số thực, nguyên nhân và split hash. Dùng lowest dev IDL để chọn checkpoint.
- **Pilot OCR/FAST (R):** giữ 5% canonical writers từ training pool để tạo dev writer-disjoint; tách cả character và line của cùng người khỏi toàn bộ pilot training (kể cả GMM/PCA/SEN). SEN pilot vẫn cần holdout riêng từ các writer còn lại. Kiểm tra coverage vocabulary và báo cáo khác biệt; pilot thiếu classes không được gắn nhãn full reproduction.
- Sau pilot, chốt hyperparameters/decoder, refit theo phạm vi dữ liệu chính thức và tái tạo artifact tương ứng. Final CNN dùng checkpoint epoch 3; FAST ablations dùng epoch 1, extended dùng epoch 2; SEN vẫn giữ holdout theo paper. Không dùng test để chọn best epoch. Không tái sử dụng pilot mapping cho final nếu mapping/data khác.

## 4. Preprocessing & Feature Extraction

| Parameter | Value | Source |
|---|---|---|
| Image mode | Grayscale | R |
| Binarization | Otsu | P3 |
| Normalized text height | 60 px | P3 §3 |
| Preserve aspect ratio | true | P3 |
| Margins (left/right; top/bottom) | 40 px each; 100 px each | P3 |
| Sliding window along centerline | 80×40 px (H×W) | P3 |
| Frame length / shift | 40 / 3 px | P3 |
| GMM window normalized | 64×32 | P3 |
| CNN/SEN normalized frame | 40×40 → 48×48 (margin 4 each side) | P1 §4.2, P10 §II, D |
| Resize interpolation | bilinear | P10 §II for the 40×40 CNN patch. R for other resize steps |
| Pixel convention | float32 [0,1], background=0. Grayscale `(255 - raw) / 255`, binary ink=1 | R |
| Data augmentation | none | R |

GMM handcrafted features (P3 §3, §6.1, P4 §IV): apply Hanning smoothing to the binary frame, compute horizontal and vertical Sobel responses, and decompose each gradient into its two neighboring directions out of eight fixed axes spaced at 45° (P6, Fig. 6). Use the coefficients of the two unit axes that reconstruct the gradient as the contributions to the corresponding planes (D). For each directional plane, compute a Gaussian-weighted sum of the original plane around each center of the `8×4` grid. This gives `8×8×4 = 256` features and PCA reduces them to 50. Fit PCA on training frames. Feed individual frames to the GMM without expanding the temporal context.

P3 §3 step 4 cites P7 §2.4, Eqs. 6–7 for local blurring. The cited kernel is `G(x,y) = (4/λ²) exp(-2(x²+y²)/λ²)` with support `[-2λ, 2λ]²`. Use `λ=8` px (R), matching the 8 px grid pitch of the `64×32` frame and the source's `64×64` / `8×8` case. Use zero extension and the weighted sum as written (R for the offline transfer). P3 does not specify λ, padding or P7's separate square-root feature transform. The prior provisional `3×3, σ=1` kernel is superseded by this cited construction.

### 4.1. Centerline và cách cắt frame (R)

| Bước | Cấu hình | Lý do |
|---|---|---|
| Bounding box và resize | Áp Otsu, lấy bounding box các pixel mực và dùng cùng box cho ảnh xám. Ảnh toàn nền được log với `no_ink`. Resize box về cao 60 px và đặt chiều rộng `max(1, floor(60 × width / height + 0.5))`. Resize ảnh xám bilinear, mask nearest neighbor. | Giữ tỷ lệ nét và không để lề vốn có trong archive chi phối độ cao chuẩn hóa. Dùng cùng tọa độ cho hai nhánh. |
| Centerline cho dòng | Với mỗi cột có mực, lấy median của tọa độ hàng có mực. Nội suy tuyến tính qua cột trống, kéo dài giá trị biên ở hai đầu và làm mượt bằng median trượt 15 cột với biên lặp. Làm tròn tới pixel gần nhất trước khi crop. | Median giảm ảnh hưởng của nét vươn cao/thấp. Nội suy giữ cửa sổ liên tục khi qua khoảng trắng. 15 px tương ứng năm bước 3 px và nhỏ hơn chiều rộng cửa sổ 40 px. |
| Tâm frame dòng | Sau khi đặt lề theo §4, dùng tọa độ tương đối với box mực có chiều rộng `W`. Tâm ngang là `x = -20 + 3i`, với `i ≥ 0` và `x ≤ W - 1 + 20`. Tâm dọc lấy từ centerline. | 20 px cho ít nhất sáu tâm frame ngoài box ở mỗi đầu, đủ cho HMM biên 5 state. Tính cả nửa cửa sổ 20 px vẫn nằm trong lề ngang 40 px. |
| Ký tự rời | Xử lý như mẫu một ký tự, với tâm dọc cố định tại giữa box đã chuẩn hóa. Tâm ngang đi từ 0 đến `W-1` theo bước 3 px, sau khi pad đối xứng đến ít nhất 13 px nếu box quá hẹp. Dùng lề §4 làm ngữ cảnh crop. | Đảm bảo ít nhất 5 frame cho HMM 5 state. Giữ tỷ lệ nét và tránh đưa chuỗi blank dài vào nhãn của ký tự. |
| Hanning và Sobel | Trước Sobel, dùng kernel 2D tách được từ hai vector `[1, 2, 1] / 4` với nền 0 ngoài crop. Đây là ba hệ số khác 0 của cửa sổ Hann 5 mẫu sau chuẩn hóa. Dùng Sobel 3×3 và thứ tự trục nhất quán với hướng ảnh. | Kernel đối xứng nhỏ làm mượt biên nhị phân trước gradient và giữ kích thước frame. |

For both outputs crop the same `80×40` source window. Use the half-open ranges `[y-40, y+40)` and `[x-20, x+20)` at integer centers. Transform the mask crop to `64×32` for the GMM, and the grayscale crop to `40×40` with 4 px of zero margin for CNN/SEN. Use nearest neighbor for this mask resize so the Hanning step takes a binary input. Store the common centers and frame indices. Compare centerline overlays and inspect glyph clipping and edge/gap coverage on pilot samples before full preprocessing. The original centerline, Hanning filter and isolated-character framing remain U.

## 5. M0/M1 — GMM–HMM & PHMM

### 5.1. M0 Architecture

Input sequence `(T,50)`. Each character uses a left-to-right HMM with 5 emitting positions (P2/P3/P5). Enter the first state, allow self-loops and steps to the next state, and exit after the fifth state (D from P5 Fig. 3). The four special models and their placement for this implementation are specified below (R). A text line concatenates HMMs in transcript order. Emission of state s:

$$p(x_t|s)=\sum_{m=1}^{M_s} w_{sm}\,\mathcal N(x_t;\mu_{sm},\mathrm{diag}(\sigma^2_{sm})).$$

Target: 36,800 untied states = 7,360×5 (P2 §5.4); each state targets 40 Gaussian mixtures (P3/P4). Actual occupancy must support mixture growth. Output includes transition/emission parameters and sufficient statistics; these are learned, not fixed hyperparameters.

Objective: maximize sequence log-likelihood with known transcript, i.e. minimize $-\sum_u\log p(X_u|C_u)$. Use embedded Baum–Welch for M0 (P5 §IV-A step 1). P3 §4.1 discusses both Baum–Welch and Viterbi training, and P2 §4.2 identifies preceding Baum–Welch statistics. Accumulate posterior counts for transitions and occupancy, first moments and second moments for each Gaussian. Update weights, means, diagonal variances and permitted transitions from these counts. A transcript-constrained Viterbi path for alignment is a separate operation. Kaldi may be used for compatible operations.

| Parameter | Value | Source |
|---|---|---|
| Covariance | diagonal | P3 |
| Initialization | uniform temporal segmentation | R |
| Initial/target mixtures per state | 1/40 | R / P3,P4 |
| EM iteration budget | 40 initially; extend if not converged | R |
| Convergence | avg train log-likelihood/frame relative gain tolerance 1e-4, patience 3 | R |
| Min Gaussian occupancy | 3 | R |
| Variance floor | 0.001 | R |
| Initial self-loop / forward | 0.5 / 0.5 where topology allows | R |
| Transition and initial-state probability updates | re-estimate trainable arcs. Entry is fixed at state 1 in this graph | P3 §4.1, P5 §IV-A, R topology |

Mixture-growth schedule (R): iterations 1–4:1; 5–8:2; 9–12:4; 13–16:8; 17–20:16; 21–24:32; 25 onward:40. At each growth stage, split eligible existing components in descending occupancy, breaking ties by component ID. A component needs estimated count ≥6 to split into two candidates with expected count ≥3 each. Split its weight equally, copy its diagonal variance, and perturb its mean by ±0.2 standard deviations along the coordinate of largest variance. Retain the smaller mixture count when there are too few eligible components. For an exact zero posterior count, retain the prior mean and variance and use a minimum weight of `1e-8` before normalization. These choices (R) preserve weight mass at the split, separate the new components along a well-supported axis and avoid division by zero. Check convergence after the final growth stage (relative gain = (LL_new−LL_old)/max(abs(LL_old),eps)). Investigate negative gains beyond numerical tolerance within unchanged mixture structure. Log effective mixture counts, LL, occupancy, transition normalization and failures.

#### 5.1.1. Đồ thị bốn lớp garbage (R)

P2 §5.5 xác nhận bốn lớp garbage. P4 §IV và P5 §VI mô tả vai trò blank ở biên và giữa ký tự trong thí nghiệm tiền nhiệm. Định nghĩa dưới đây là cấu hình tái lập. Mỗi lớp có 5 ID phát xạ riêng để tổng vẫn là `7.360 × 5 = 36.800`.

| Token | Topology và vị trí | Lý do |
|---|---|---|
| `<line_start>` | Bắt buộc ở đầu dòng DGRL. Năm state nối tiếp, có self-loop. | Tách vùng lề trái khỏi ký tự đầu. |
| `<line_end>` | Bắt buộc ở cuối dòng DGRL. Năm state nối tiếp, có self-loop. | Tách vùng lề phải khỏi ký tự cuối và cho phép học phân phối riêng ở mỗi biên. |
| `<short_gap>` | Tùy chọn một lần giữa mỗi cặp token nội dung. Đi vào state 1, có thể thoát sau bất kỳ state nào, không self-loop. Nhánh đi thẳng và nhánh qua gap có trọng số cố định 0.5 mỗi nhánh. | Ký tự chạm nhau có thể đi thẳng. Gap chỉ chiếm 1–5 bước frame, giới hạn vùng gán cho khoảng trống. |
| `<unknown>` | Thay tag DGRL toàn `0xff` hoặc ký tự đã decode hợp lệ nằm ngoài vocabulary trong transcript train đã xử lý. Năm state nối tiếp, có self-loop. | Cho phần có vị trí trong transcript đi qua mô hình riêng. Ghi riêng lý do `raw_garbage` hoặc `oov` và giữ transcript gốc. Byte lỗi decode được log như lỗi parser. |

GNT goes directly through its lexical HMM. DGRL graph is `start → content (optional gap → content)* → end`, with at least one lexical or unknown token. Use the reference token sequence for training/alignment and all lexical classes plus the unknown arc for recognition. For `<short_gap>`, each of the first four states starts with probability 0.5 to advance and 0.5 to exit. State 5 exits with probability 1. Self-loop/forward settings for the other models follow §5.1. Estimate the permitted emitting-state transitions with EM.

Initialize lexical emissions by uniform segmentation of GNT frames, mapping frame index `i` in a length-`T` sequence to zero-based state `floor(5i/T)`. Initialize start/end emissions from their six out-of-box frame centers nearest the ink box on each side, sorted left to right and divided the same way. Initialize gap emissions from internal runs of empty ink columns at least 3 px wide, using the pooled frame moments for each of its five states. If there are no seed runs, use pooled training moments as initialization and flag the condition. These seeds only initialize parameters, and EM decides gap placement. Initialize all five unknown emissions with pooled training frame mean and diagonal variance because the transcript locates the unknown in token order but gives no frame boundaries. Require real positive training occupancy and reachable paths for all required states before export. Report unsupported classes or failed alignment instead of manufacturing observations.

### 5.2. M1 Architecture — Parsimonious HMM

Use P2 §4.2 and P4 §III, Algorithm 1. Keep all five emitting positions in each lexical HMM. State tying changes which emission distribution each position points to. Three states per character is the ratio `22080 / 7360` over shared emission IDs.

1. Save occupancies, first moments and second moments from M0 for each pair `(character, position)`. P2 §4.2 refers to posterior-weighted statistics from Baum–Welch. P4 Algorithm 1 step 3 describes statistics from a state-level forced alignment. Use posterior weights in the P2 path. Retain the hard-alignment variant as a separate P4 option.
2. For each position, build a question set from recursive binary K-means on lexical groups at that position. Use one mean vector per lexical class and use state occupancy as its sample weight, so sparse classes contribute less to the centers while staying indivisible (R). Run the 10 seeded restarts independently so their pooled likelihood gains can be compared. Select the best nonempty partition by gain. Recurse to singleton leaves where a legal partition exists. Each internal node gives a membership question from its descendant classes. If K-means cannot split identical means, use a deterministic midpoint split of sorted lexical IDs to generate candidate questions (R). The later likelihood threshold still decides whether those questions are used in state tying.
3. For a set of states $S$, sum its occupancy $N$, first moment $m$ and second moment $Q$. Use $\mu=m/N$, $\Sigma=Q/N-\mu\mu^\top$ and $L(S)=-N[D(1+\log(2\pi))+\log|\Sigma|]/2$ (P2 Eqs. 8–12, P4 Eqs. 5–7). Compute split gain $L(S_y)+L(S_n)-L(S)$ for the yes/no subsets. Use a max-priority queue to expand the highest-gain leaf with a legal question. Skip empty or unsupported children. Record the covariance regularization, determinant computation and tie-breaking used (R).
4. At each position, start merging at its pre-merge leaf budget. Compute merge cost $L(A)+L(B)-L(A\cup B)$ and merge the lowest-cost pair with a min-priority queue. Refresh scores involving the merged cluster. Only compare clusters of the same HMM position (P2 §4.2/Table 2). Keep the garbage emissions separate (R). The published split threshold and budgets are U.
5. Train a tied GMM–PHMM before generating the CNN targets (P4 Algorithm 1 steps 6–7, P2 §3). Initialize one diagonal Gaussian per tied lexical state using its pooled moments, then reuse the M0 growth/EM schedule. Copy transition probabilities from M0 and re-estimate permitted arcs while keeping the tied map fixed. Copy the separate garbage mixtures and update them with EM without resetting them to one component (R). Pooling gives a consistent starting distribution for each lexical cluster. Retaining the garbage mixtures avoids recomputing distributions for states whose membership did not change. The authors' exact re-estimation schedule is U.

| Parameter | Value | Source |
|---|---|---|
| Initial states | 36,800 | P2 |
| Target tied states | 22,080 | P1/P2 |
| Trees | 5, one per original state position | P2 |
| Question generation | data-driven, K-means K=2 | P2/P4 |
| K-means init / n_init / max_iter | k-means++ / 10 / 300 | R |
| Split | top-down, likelihood gain | P2/P4 |
| Split threshold | finite gain > 0. Start with one leaf per lexical position tree | R |
| Lexical target | 4,412 per position. Keep the 20 garbage emissions separate | R |
| Pre-merge budget | 4,854 lexical leaves per position, i.e. `ceil(1.10 × 4,412)` | R |
| Regularization in tying score | Symmetrize pooled covariance and floor eigenvalues at `1e-3` before log determinant | R |
| Merge | bottom-up minimum-priority queue, min likelihood decrease | P2/P4 |
| Seed | 42 | R |

Equal position budgets give `5 × 4,412 + 20 = 22,080` and avoid choosing a different target for each position without evidence. Reserving the 20 special states keeps line margins, gaps and the unknown model distinct from normal character emissions. The 10% overshoot leaves 442 merges per position to reconsider split decisions, with a bounded pair count. The covariance floor keeps the score finite for uncommon classes. Break equal scores by sorted lexical IDs. For a subset with `C` supported lexical classes and `G` enabled garbage classes, use `min(C, max(1, floor(0.60 × (C + G)) - G))` target lexical leaves per position and cap the overshoot at `C`. Keep subset artifacts tied to this vocabulary.

If legal splits cannot reach the pre-merge budget but already meet the target, merge the available leaves and log the actual starting count. If the split stops below the target or a required state has no support, fail the full run and report the position, coverage and gain distribution. Validate reachability and persist the correspondence between original and tied IDs.

### 5.3. Alignment & artifact contract

Run transcript-constrained Viterbi forced alignment with the trained tied GMM–PHMM to produce one tied-state ID per valid training frame (P2 §3, P3 §4.2, P4 Algorithm 1). Save the map, trees/questions, vocabulary/garbage map, transitions, emissions, PCA, state priors, graph, alignment manifest and artifact hashes. Full-run state IDs are in `[0,22079]`. Validate probabilities, reachable paths and frame/label lengths. Record alignment success and exclusions. P3 §6.4/Table 10 investigates CNN realignment on a different configuration. P2 does not specify a CNN realignment schedule for the 7,360-class baseline. Start with fixed GMM–PHMM targets (R) and keep any CNN realignment as a separately logged dev experiment. Decode ICDAR lines without a reference transcript.

## 6. M2 — CNN–PHMM writer-independent recognizer

Architecture P1 Fig. 4 (HCTR branch), P2 §5.2.1. Input `(B,1,48,48)` where B counts **frames**. All conv stride 1 and Conv→BN→ReLU. Pool kernel 3×3, stride 2. Padding and resulting spatial sizes are R/D.

P2 §5.2.1 specifies the SGD schedule below in its 3,980-class experiment. Section 5.4 reports 36,800 untied and 22,080 tied outputs for the 7,360-class comparison. P1 §4.2 states that FAST inherits the writer-independent network and strategy and Fig. 4 explicitly shows the 22,080-way head. The spec uses the cited schedule for that head. P10 Table I gives a precedent for zero padding on the first Conv and one-pixel padding on the subsequent 3×3 Convs, plus unpadded pooling. Its pooling placement differs. Follow P1 Fig. 4 for the current order and retain the padding as R/D. Numeric checkpoints and the original alignment files are unavailable in the public IAM repository.

| Layer | In→out channels/units | Kernel | Padding | Output spatial |
|---|---|---|---|---|
| Conv1 | 1→100 | 3×3 | 0 | 46×46 |
| Pool1 | 100→100 | 3×3 | 0 | 22×22 |
| Conv2 | 100→100 | 3×3 | 1 | 22×22 |
| Conv3 | 100→200 | 3×3 | 1 | 22×22 |
| Conv4 | 200→300 | 3×3 | 1 | 22×22 |
| Conv5 | 300→300 | 3×3 | 1 | 22×22 |
| Pool2 | 300→300 | 3×3 | 0 | 10×10 |
| Conv6 | 300→300 | 3×3 | 1 | 10×10 |
| Conv7 | 300→400 | 3×3 | 1 | 10×10 |
| Conv8 | 400→500 | 3×3 | 1 | 10×10 |
| Conv9 | 500→500 | 3×3 | 1 | 10×10 |
| Pool3 | 500→500 | 3×3 | 0 | 4×4 |
| Conv10 | 500→500 | 3×3 | 1 | 4×4 |
| Conv11 | 500→600 | 3×3 | 1 | 4×4 |
| Conv12 | 600→700 | 3×3 | 1 | 4×4 |
| Conv13 | 700→700 | 3×3 | 1 | 4×4 |
| Pool4 | 700→700 | 3×3 | 0 | 1×1 |
| Conv14 | 700→700 | 1×1 | 0 | 1×1 |
| Flatten | 700 | — | — | — |
| FC1 + ReLU | 700→500 | — | — | — |
| FC2 logits | 500→22080 | — | — | — |

14 Conv + 2 FC, no GRU/LSTM/HAM/CTC in this recognizer. FC1 ReLU is R; final logits without Softmax before CE. Pool ceil_mode=false, conv/linear bias=true, BN eps=1e-5, BN momentum=0.1, BN affine=true, dropout=0 (R).

Loss P1 Eq. 2: $L_{HMM}=-\sum_t\log p_\Theta(s_t|x_t)$, implement CE mean over valid frame targets (R reduction). Inference uses log-softmax and decoder, not independent character argmax.

| Training parameter | Value | Source |
|---|---|---|
| Optimizer | SGD | P1/P2 |
| LR | 0.01 | P2 |
| Momentum | 0.9 | P2 |
| Weight decay | 0.0001 | P2 |
| Batch | 1000 frames effective | P2 |
| Epochs | 3 | P2 |
| Schedule | LR ×0.92 each 4000 optimizer batches | P2 |
| Initialization | Conv Kaiming normal, Linear Xavier uniform, bias zero | R |
| Nesterov / clipping | false / disabled | R |
| Shuffle / precision | true / FP32 | R |
| Final checkpoint | epoch 3 | R |
| Seed | 42 | R |

If VRAM insufficient, microbatch/gradient accumulation, log physical/effective batch and BN behavior; do not silently claim equivalence with large batch. One epoch = one pass over manifest valid training frames. Baseline test CER reference 9.17% (P1 Table 5/P2 Table 8).

## 7. M3 — Style Extractor Network (SEN)

Input complete image represented by frame sequence `(B,T,1,48,48)`, B counts **images**, character or line. Shared per-frame CNN P1 Table 4:

| Layer | In→out | Kernel | Stride | Padding | Output H×W |
|---|---|---|---:|---:|---|
| Conv1 | 1→50 | 3×3 | 1 | 0 | 46×46 |
| Pool1 | 50→50 | 3×3 | 2 | 0 | 22×22 |
| Conv2 | 50→100 | 3×3 | 1 | 1 | 22×22 |
| Pool2 | 100→100 | 3×3 | 2 | 0 | 10×10 |
| Conv3 | 100→150 | 3×3 | 1 | 1 | 10×10 |
| Pool3 | 150→150 | 3×3 | 2 | 0 | 4×4 |
| Conv4 | 150→200 | 3×3 | 1 | 1 | 4×4 |
| Pool4 | 200→200 | 3×3 | 2 | 0 | 1×1 |
| Conv5 | 200→250 | 1×1 | 1 | 0 | 1×1 |

Pooling padding is inferred from P1 Table 4. Use Conv→BN→ReLU and the M2 initialization/defaults for the per-frame CNN (R for SEN BN and initialization). Flatten each valid frame to 250D. A single forward recurrence maps `(B,T,250)` to `(B,T,200)`. Masked mean pooling (P1 Eq. 14) gives `(B,200)`, followed by the 1,836-way writer classifier (P1 Table 4). Use a zero initial state and no dropout (R).

Implement the recurrence in P1 Eqs. 10–13 as the default. Using column vectors:

```text
r_t = sigmoid(W_r x_t + U_r h_{t-1} + b_r)
z_t = sigmoid(W_z x_t + U_z h_{t-1} + b_z)
n_t = tanh(W_n x_t + U_n (r_t ⊙ h_{t-1}) + b_n)
h_t = z_t ⊙ h_{t-1} + (1 - z_t) ⊙ n_t
```

Each `W` has shape `(200,250)` and each `U` has shape `(200,200)` (D). This resolves the inconsistent recurrent dimensions printed in Table 4 using Eq. 10–13 and the stated hidden width. Interpret the reset bias in Eq. 10 as a learned gate bias (D). The previous `nn.GRU` choice is an optional R variant. Its candidate equation applies the reset after the hidden affine, so record which recurrence generated each SEN checkpoint. The authors' actual HCTR GRU code is still U.

For deterministic initialization, initialize input matrices `W` with Xavier uniform, recurrent matrices `U` orthogonally, and all gate biases to zero (R). The paper does not specify GRU initialization; orthogonal recurrent matrices are chosen to preserve hidden-state scale at initialization. Initialize the writer classifier with Xavier uniform and zero bias (R).

`encode(frames,lengths)` returns local hidden states `(B,T,200)` and global `(B,200)`; `forward` returns writer logits. Process only valid frames through CNN (including BN), use packed GRU or equivalent and masked mean; padding must not enter BN statistics, loss, LR counter or embeddings. Length bucketing; no truncation of valid frames just for batching.

Use a logical batch of 64 complete images (R) and configurable physical image microbatches for memory. Accumulate each microbatch's mean IDL weighted by its image count so one optimizer update represents the logical batch. The profile's aspect-ratio length estimate is only for bucketing; `FrameReader` supplies the actual valid lengths and every valid frame is kept. If a physical batch contains one valid frame, use frozen BatchNorm running statistics for that singleton and log the fallback (R).

IDL P1 Eq. 21: $L_{IDL}=-\sum_u\log p_\Gamma(ID_u|X_u)$; CrossEntropyLoss(mean over images), writer ID not character ID.

| Training parameter | Value | Source |
|---|---|---|
| Optimizer/LR | SGD / 0.1 | P1 |
| Momentum/weight decay | 0.9 / 0.0001 | P1 |
| Effective batch | 64 complete images | R |
| Max epochs | 50 | R |
| LR factor/interval | 0.92 / 4,000,000 time steps | P1 |
| Scheduler interpretation | valid frames processed, cumulative | R |
| Early stopping | dev IDL, patience=5, min_delta=0.0001 | P1 principle / R values |
| Gradient clip | global norm 5.0 | R |
| Checkpoint | lowest dev IDL | R |
| Augmentation/precision/seed | none / FP32 / 42 | R |

Log `valid_frames_seen`, `images_seen`, `optimizer_steps`, epoch, LR and dev IDL/accuracy; decay once per crossed threshold (not per image/batch). Counter unit remains an interpretation of paper wording, not confirmed. Use length-aware microbatches when necessary; record actual sample-weighted gradient accumulation and BN behavior. Evaluate accuracy on same-class held-out images, no accuracy target from paper. Save classifier and encoder state, writer mapping, preprocessing contract.

## 8. M4–M6 — FAST Writer Adaptation

### 8.1. Shared dataflow

```
line image -> synchronized frame sequence X
  |-> pretrained SEN CNN + GRU -> local H[T,200] and global g[200]
  |                              -> fusion -> c[T,200] -> ADA1..ADA5
  |-> pretrained CNN recognizer <- style-dependent bias per frame/channel
                                      -> state logits [T,22080] -> PHMM decoder
```

Backbone weights and BN running buffers frozen; SEN encoder, transformations and adaptation layers trainable; remove writer classifier. Do not wrap backbone forward in `no_grad` during joint training because gradients must flow through frozen operations to adaptation/SEN. Inference: extract style from the same current line, no ground-truth transcript, writer ID, pseudo-label or test-time gradient update.

### 8.2. Style extraction & fusion

Global `g = mean(h_t)` over valid timesteps (P1 Eq. 14). Fig. 5 illustrates concatenation of the current state and neighbors. P1 §4.2.1/Table 5 specifies `tau ∈ {0,1,2,3}`. Use all offsets `-tau…+tau` in order (R for the complete window convention), giving `l_t = concat(h[t-tau],...,h[t+tau])` and `d = 200*(2*tau+1)` (D under this convention). Clamp indices to the first/last valid frame (R). Broadcast the global vector over valid timesteps. P1 gives no boundary rule or explicit local input width.

All transformation layers use two Linear+ReLU stages; final style vector always 200D (R dimensions; P1 Eq.15–17 and §4.2.1 topology).

| Model | Fusion strategy | Transformation |
|---|---|---|
| M4 | `without_global` | local d → 200 → 200 |
| M5 | `connection_1` | concat(global,local) (200+d) → 200 → 200 |
| M6 | `connection_2` | global 200→200→100; local d→200→100; concat →200 |

Use one configurable `StyleFusion` class, calculate d at runtime/config validation. M4 must not access global features in adaptation; M5 transforms only after concatenation; M6 independently transforms both branches. Use Xavier uniform, zero bias (R). Record parameter counts; equal final dimension does not imply equal trainable parameters.

**Lý do chọn cấu hình (R).** Dùng tất cả offset trong cửa sổ để mỗi lần tăng `tau` thêm một cặp hàng xóm ở hai phía. Lặp frame hợp lệ ở biên giúp giữ đủ chiều đầu vào trên cả dòng ngắn. Giữ output 200D cho mọi fusion, bằng chiều hidden của SEN, để dùng cùng cấu hình adapter. Chia 100D mỗi nhánh của Connection 2 để dành dung lượng biểu diễn bằng nhau cho global và local. Giữ hai lớp Linear+ReLU theo P1 Eqs. 15–16.

### 8.3. Adaptation layers (shared)

P1 Eqs. 18–20 project style to one bias per output channel and add it to the normal convolution bias. Eq. 18 names an activation `f` without specifying it. Fig. 5 illustrates three attachments to generic hidden layers and gives no count or layer indices for the CASIA experiment. Use five projections on Conv1–5 (R) based on P2 §4.3 Eqs. 13–15 and §5.3.1/Table 6 for WCNN. P2 explicitly shows pre-BN injection for WCNN. P1 Fig. 4 uses BN before ReLU, and Eqs. 19–20 omit BN from the written expression.

| Module | Target | Linear input→output | Params incl. bias |
|---|---|---|---:|
| ADA1 | Conv1 | 200→100 | 20100 |
| ADA2 | Conv2 | 200→100 | 20100 |
| ADA3 | Conv3 | 200→200 | 40200 |
| ADA4 | Conv4 | 200→300 | 60300 |
| ADA5 | Conv5 | 200→300 | 60300 |
| Total | | | 201000 |

Projection activation identity, weights Normal(mean=0,std=0.001), bias zero (R). For each valid frame t and adapted conv k: `a = Linear_k(c_t)` → broadcast `(C,1,1)` → `y = ReLU(BN_frozen(Conv(x_t) + a))`. Injection after Conv and before BN/ReLU (R, consistent with bias interpretation but exact code unavailable). No adapter on Conv6–14. Test exact baseline equivalence with adapters explicitly zeroed, near-baseline behavior with proposed initialization; preserve checkpoint baseline weights and buffers bytewise or tensor equality after joint steps.

**Lý do chọn cấu hình (R).** Dùng Conv1–5 và vị trí trước BN theo đối chứng WCNN cùng backbone trong P2. Identity cho phép style tăng hoặc giảm bias. Khởi tạo chuẩn nhỏ để đầu ra ban đầu gần backbone và vẫn đưa gradient về fusion/SEN ở bước đầu. Giữ BN của backbone ở eval mode để thống kê của mô hình pretrained cố định trong joint training.

### 8.4. Joint training

Input line sequence and matched tied-state labels. Use line-only training (R). P1 Eq. 22 describes a line-conditioned objective. Section 4.2 does not enumerate the joint-training samples. Optimize the SEN encoder and fusion/adapter parameters under state-level CE and freeze the recognizer per P1 Algorithm 1 and §4.2. The prose immediately before Eq. 22 lists a different pair of symbols. Use the parameters in Eq. 22, Algorithm 1 step 3 and §4.2, which agree on updating the SEN and added layers. Eq. 22 sums per-frame losses. This spec uses a mean over valid frames (R). Supply the same aligned line to both branches and remove the writer classification head.

| Parameter | Value | Source |
|---|---|---|
| Optimizer/LR | SGD / 0.001 | P1 |
| Momentum | 0.9 | P1 |
| Weight decay | 0.5 | P1 |
| Batch size | 1 complete line | P2-inspired R |
| Epochs ablation | 1 | R, inferred from extension description |
| Extended total epochs | 2 | P1 |
| Scheduler | none | R |
| Gradient clip | global norm 5.0 | R |
| Precision/seed | FP32 / 42 | R |
| Frozen | CNN backbone including BN stats | P1 weights / R BN |
| Trainable | SEN encoder, transformation, adapters | P1 |
| Checkpoints | epoch 1 for all ablations, epoch 2 for extended | R |

Weight decay 0.5 is printed in P1 §4.2 and must be tried first; not silently changed to 0.0005. If pilot fails, compare 0.5/0.0005/0.0001 only on dev, document result and freeze one shared protocol for all ablations. Start all 12 from identical M2/M3 checkpoint hashes; independent run seed and same data order/protocol. Extended run resumes M6.3 including optimizer state (R). Any divergence, OOM or gradient accumulation changes must be logged. Use valid-frame microbatching/checkpointing if necessary while preserving same line-level loss/gradients.

## 9. Decoder & metrics

Implement PHMM WFST/Viterbi decoding (P3 §§4–5, P2 §3). P3 Eq. 3 gives the posterior-to-likelihood conversion. Use emission score `log_softmax(logits) - log(prior)` with the pooled tied-state frequencies from training alignment. Add trained transition log probabilities along the path. Associate output characters with completed lexical HMM paths so states shared between characters keep their correct path labels. Use the vocabulary and garbage graph with no corpus language model (P1 §2.1). The graph admits arbitrary sequences from the lexical inventory. The original graph and beam/acoustic scaling settings remain U.

For the graph in §5.1.1 (R), line edges and gap emit no output token. A completed unknown path emits one dedicated unknown marker, kept as one item in edit distance and distinct from every reference item and every lexical symbol. This preserves the error signal if a path explains a handwritten region with the unknown model. Use additive weight 0 on the decoder's token-choice and line-termination arcs, so no vocabulary-dependent cost is charged per character. Apply any explicit insertion penalty separately. Keep the gap-branch weights and HMM transition costs. Preserve punctuation characters present in the lexical inventory. Record the chosen state path for M7.

| Parameter | Value | Source |
|---|---|---|
| State prior smoothing | additive 1e-8, normalize | R |
| Alignment beam / retry | 10 / 40 | R |
| Decoding beam / max_active | 15 / 7000 | R |
| Acoustic scale / insertion penalty | 1.0 / 0.0 initially | R |
| Language model | disabled | P1 |

Tune pruning and acoustic scale on pilot dev. P9 §II-C compares each prediction to its line transcript using character-level edit distance and reports CR and AR. FAST CER corresponds to `100 × (1 − AR)` when AR is a fraction and the inputs and alignment are the same (D). P3 §6 counts OOV reference characters as errors. Keep them in the denominator. The papers give no complete Unicode, punctuation or space normalization recipe for FAST. For the initial scorer (R), use NFC on both input strings, preserve reference punctuation and whitespace, and remove only the three explicit non-output path tokens. Log decode failures, OOV and the original reference/prediction. An empty prediction contributes all reference characters as deletions.

Corpus CER: `100 * sum(S+D+I) / sum(reference_char_count)` (P1 Eq.23). Use Unicode characters after fixed normalization; preserve exact original predictions/reference. No averaging per-line CER, no WER as required HCTR metric. Report total edit counts, reference characters, per-writer CER as optional diagnostic, loss, training/inference time, hardware and peak memory (R). SEN report dev IDL and optional top-1 writer accuracy, not HTR CER.

## 10. Experiment matrix and reference results

P1 Table 5 and §4.2.1; numbers below are paper targets, not mandatory exact thresholds.

| Run ID | Model | tau | Epoch budget | Reference CER (%) |
|---|---|---:|---|---:|
| E00 | M2 CNN–PHMM | — | 3 | 9.17 |
| E01 | M3 SEN | — | max 50, early stop | N/A |
| E02 | M4 Without Global | 0 | 1 | 9.10 |
| E03 | M4 Without Global | 1 | 1 | 9.05 |
| E04 | M4 Without Global | 2 | 1 | 8.97 |
| E05 | M4 Without Global | 3 | 1 | 8.94 |
| E06 | M5 Connection 1 | 0 | 1 | 8.86 |
| E07 | M5 Connection 1 | 1 | 1 | 8.83 |
| E08 | M5 Connection 1 | 2 | 1 | 8.80 |
| E09 | M5 Connection 1 | 3 | 1 | 8.83 |
| E10 | M6 Connection 2 | 0 | 1 | 9.22 |
| E11 | M6 Connection 2 | 1 | 1 | 8.88 |
| E12 | M6 Connection 2 | 2 | 1 | 8.73 |
| E13 | M6 Connection 2 | 3 | 1 | 8.71 |
| E14 | M6.3 extended | 3 | 2 total (resume E13) | 8.51 |

E14 association with best Table 5 config is the chosen R implementation. 15 neural training stages/runs including continuation, not 15 distinct architectures from scratch. GMM/PHMM stages separate. Prioritize E00/E01/E13/E14 before remaining ablations. Target improvement of paper: absolute 0.66 percentage points and relative ~7.20% CER; report actual difference even if negative.

### Optional M7 — WCNN–PHMM (Fig. 9)

Reuse the trained CNN–PHMM and its state labels. P2 §4.3, Eqs. 13–19, Algorithms 1–2, and §5.3.1/Table 6 specify a learned code `V_r` (200D per physical training writer) and five linear matrices `A_p` for the first five Convs. Add `A_p V_r` as a per-channel bias before BN and ReLU. Eq. 13 uses a matrix product without a separate adapter intercept, giving 200,000 projection weights with M2's channel counts (D).

**Training (P2):** randomly initialize `A,V`, freeze the pretrained CNN and apply SGD to `A,V` with summed state CE over one complete line per update. Use LR 0.001 initially and decay by 0.8 after 5 million training frames. Count frames cumulatively and apply the factor at each threshold (R interpretation of the schedule). The paper gives no numeric stopping criterion or initialization distribution.

**Adaptation (P2):** decode the support lines with the writer-independent CNN–PHMM and retain its predicted state paths. Initialize a fresh random code for each unseen writer. Optimize only that code against the predicted frame states with LR 0.001, then decode using the adapted code. A further pass can refresh targets from the preceding decode. The exact number of code updates and the support selection, order and overlap with the scored lines in P1 Fig. 9 remain U.

**Cấu hình đối chứng (R).** Initialize adaptation matrices with Xavier uniform and writer codes with `Normal(0, 0.01)` using seed 42. This gives a small initial bias and permits gradients into both parameter sets. Run up to 3 training epochs and pick the checkpoint with the lowest dev CER using the same adaptation procedure on held-out writers. For the support-size curve, shuffle each writer's sorted line IDs with a fixed seed. Reserve the first 40 as a support pool and score the remaining lines for all configurations, including M2 and FAST. For each `k`, reset that writer's code to the same seeded initialization and take the first `k` support lines. Run one SGD update per support line with gradient norm clipping at 5.0, then decode the scored lines. Nested support sets isolate the effect of `k`. Disjoint, fixed scored lines keep the CER denominator comparable. Clipping limits the effect of long lines under summed CE. Require at least 41 lines per writer for the full curve, and report any writer exclusions. On a pilot with fewer lines, limit the maximum `k` and report the smaller range. Freeze the protocol on dev before using ICDAR.

P1 Fig. 9 reports 9.17% for the writer-independent baseline and 8.51% for single-line FAST. Its writer-code curve gives 9.53%, 9.02%, 8.60%, 8.58%, 8.54%, 8.55%, 8.56%, 8.53% for 1, 10, 15, 20, 25, 30, 35, 40 support lines, respectively. P2 §5.4/Table 8 reports 8.60% and 8.42% without LM for second and third passes in its separate 7,360-class experiment.

### FAST style visualization (Fig. 7–8)

Use t-SNE to project line style embeddings from seven writers to 2D (P1 §4.2.1/Fig. 7). Include representative line images for the comparison among writers 1, 6 and 7 shown in Fig. 8. Use a fixed seed and record sample selection and settings (R). Exact sample IDs, t-SNE settings and the checkpoint used for the published plot are U. If comparing SEN-only and post-joint embeddings, label that comparison as an additional analysis (R).

## 11. Functional Requirements

- FR-001: MUST keep HCTR pipeline separate from IAM/CTC; no silent simplification of PHMM.
- FR-002: MUST parse GNT/DGRL, persist canonical manifests, source splits, exclusions and vocabulary/writer maps; prevent test leakage at all stages.
- FR-003: MUST generate synchronized features and image frames with tested preprocessing and train-only PCA.
- FR-004: MUST implement M0/M1 training/state tying from audited methods, produce 22,080 legitimate tied classes for full reproduction and valid forced alignment; no synthetic substitute labels for full runs.
- FR-005: MUST implement M2 exact layer ordering of Fig. 4 plus documented R padding, HMM-state CE and inherited schedule.
- FR-006: MUST implement M3 Table 4 and writer IDL, masked variable-length handling, holdout, independent checkpoint.
- FR-007: MUST implement configurable M4/M5/M6, tau validation, adaptive bias and frozen backbone; remove classifier in joint training.
- FR-008: MUST use shared initial checkpoints/config and decoder across 12 ablations; only fusion and tau vary in primary experiment.
- FR-009: MUST use decoder with learned state mapping/priors/transitions and corpus CER; never tune on ICDAR test.
- FR-010: MUST save model and optimizer/scheduler state, RNG state, counters, sampler position or documented epoch-boundary resume, code revision, library versions, seed, hardware and exact input artifact hashes.
- FR-011: MUST log raw/used counts, writer/class coverage, failed alignments, loss/metrics, parameters, timing, training budget, checkpoint source and evaluation predictions per run.
- FR-012: MUST support local/Colab/Kaggle through configurable paths and reusable modules; notebook cells orchestrate code, no duplicated architecture per ablation. Do not assume internet/GPU availability; include dependency/setup checks.
- FR-013: MUST run unit/smoke tests and pilot on dev before full training; fail with clear error on invalid state map, unresolved required preprocessing, missing artifact or impossible split.
- FR-014: MUST distinguish actual reproduced results from paper reference values and from optional extensions; do not claim complete FAST reproduction with only baseline or SEN.

## 12. Deliverables & recommended layout

Adapt to existing repository structure after inspecting it; do not overwrite unrelated IAM/HVTR work. Names below are recommendations (R), not paper structure.

```text
configs/chinese/                 # preprocessing, gmm_hmm, phmm, cnn_phmm, sen, fast, decoder
src/
  datasets/                       # GNT/DGRL parser, manifest, sampler
  preprocessing/                  # centerline, frames, gradients, PCA
  hmm/                            # GMMHMM, state tying, alignment, decoder
  models/                         # CNNRecognizer, SEN, StyleFusion, AdaptationLayer, FAST
  training/                       # reusable training and resume
  evaluation/                     # CER, visualization, reporting
notebooks/chinese/
  01_prepare_dataset.ipynb
  02_train_gmm_phmm.ipynb
  03_generate_alignments.ipynb
  04_train_recognizer.ipynb
  05_train_sen.ipynb
  06_train_fwa.ipynb               # selects strategy/tau/epochs via config
  07_writer_code_comparison.ipynb  # optional
  08_style_visualization.ipynb
checkpoints/chinese/
experiments/chinese/
docs/chinese/CHINESE_TRAINING_AUDIT.md
README.md
```

Required interfaces (names adaptable): `GMMHMM.fit(sequences,transcripts)`, `StateTying.fit(stats)`, `PHMMDecoder.decode(log_emissions)`, `CNNRecognizer.forward(frames)->[B,22080]`, `SEN.encode(frames,lengths)->([B,T,200],[B,200])`, `SEN.forward()->[B,1836]`, `StyleFusion.forward()->[B,T,200]`, `AdaptationLayer.forward(style)->channel_bias`, `FAST.forward(frames,lengths)->[B,T,22080]`. Keep losses and metrics reusable. Config must validate runtime dimensions, especially `local_dim=200*(2*tau+1)`. No fixed 1400 across all variants. Provide CLI or notebook execution instructions, dependency lock/environment and sample config for smoke vs full run.

## 13. Success Criteria & preflight gates

| ID | Measurable criterion |
|---|---|
| SC-001 | Manifest audit records exact used counts; no ICDAR leakage; vocabulary and writer mapping valid (target 7360/1836). |
| SC-002 | GMM LL/occupancy finite; legitimate PHMM state count 22080; alignment/decoder tests pass; each used frame has one valid label. |
| SC-003 | M2 completes 3 epochs and yields line-level CER with valid decoding; paper reference 9.17% recorded. |
| SC-004 | SEN completes training with dev-selected checkpoint, IDL/accuracy logs and passing padding invariance tests. |
| SC-005 | All fusion/tau configurations pass shape/gradient/freeze checks; E13/E14 complete before expansion. |
| SC-006 | 12 Table 5 runs use same initial checkpoints, fixed protocol; final CER table includes E14 and differences from paper (or explicitly marked incomplete). |
| SC-007 | Each reported number traceable to run config, checkpoint, artifact hashes, split, predictions and environment. |
| SC-008 | No exact numerical-match guarantee; discrepancies analyzed with source-audit gaps, data differences, decoder and training behavior. |

### Required tests before full run

1. Parser encoding/metadata, sample counts and writer/partition leakage checks.
2. Synthetic HMM likelihood and forward/backward normalization, state tying deterministic and legal; forced alignment path checks.
3. Synchronized image/feature frame index check and shape tests.
4. CNN/SEN/FAST forward and backward; overfit tiny training subset; validate CTC is absent.
5. SEN padded frame invariance and scheduler threshold tests; writer holdout isolation.
6. Zero-bias FAST matches baseline; exact frozen weights and BN buffers; nonzero gradients for trainable modules; no gradients into frozen params.
7. Decoder synthetic known path/garbage/OOV test; CER substitution, insertion, deletion, empty prediction tests.
8. Checkpoint resume, counters, optimizer and reproducible data order; actual memory/disk profiling, fail-safe for huge datasets.

## 14. Unresolved audit items & implementation policy

| Item | Status / handling |
|---|---|
| Recognition vocabulary and garbage mapping | 7,356 lexical + 4 garbage confirmed from P2/P8. The original four-class map is U. Use the R graph and assignment in §5.1.1. Verify that observed training frames support all required states and that valid references are reachable |
| Centerline, Hanning and isolated-character framing | Original implementations U. Use §4.1 (R) and inspect frame synchronization, edge coverage and glyph crops on pilot data |
| Exact SEN manifests and writer mapping | Original split U. Use §3.3 (R) and verify the derived 1,836 writer IDs, real counts and the 4,719-line discrepancy under the assumption in §3.1 |
| GMM initialization details, mixture split and state occupancy | Baum–Welch and 40-mixture target are sourced. §5.1 defines the numerical choices (R). Validate occupancy, finite likelihood and mixture growth |
| PHMM question assignment, split budget, tied re-estimation and CNN realignment | §5.2–5.3 define the R choices for these gaps in the original recipe. Validate split feasibility, 22,080 supported IDs and alignment coverage |
| Original state mapping, pretrained HMM/CNN/SEN, decoder graph | U: reconstruct artifacts if not provided; no assumption identical to original |
| SEN GRU equations | P1 Eqs. 10–13 default, with dimensions derived from the recurrence. R: one forward layer, zero initial state, and optional PyTorch GRU variant. U: original implementation |
| SEN 4M time-step unit | R: valid frames; log all counters |
| FAST transform dimensions, adaptation count/locations, projection activation, injection, and local window/boundaries | P1 defines the fusion wiring and channel bias. R: Section 8 defaults, with WCNN evidence separated |
| FAST joint data, epoch 1 assumption, BN behavior and batch size | R: Section 8; audit if evidence emerges |
| Joint weight decay 0.5 | P1 printed; dev-only pilot sensitivity if needed |
| Decoder normalization, garbage graph and beam/scale | P3 counts OOV as errors. P9 specifies edit counts. Use §9 (R) for the original settings still U and validate on pilot dev |
| Optional M7 convergence, initialization and adaptation support | The original stop/init settings and Fig. 9 support protocol remain U. Use §10 (R) with nested support sets and a fixed scored set |
| Compute environment & runtime feasibility | U: profile before scaling; no claimed training duration |

If audit reveals conflicting information, stop that affected full-run stage, preserve findings, update provenance/config through explicit review. For noncritical implementation details use deterministic R defaults and tests. If full reproduction infeasible, report simplified protocol separately, with changed dataset/classes/architecture and results not directly equivalent to P1. Do not require obtaining unavailable original artifacts as a precondition for all coding; small synthetic/subset smoke implementations can proceed, but full claims must meet gates.

## 15. Source References

### 15.1. Quan hệ trích dẫn

| Nguồn | Quan hệ với FAST 2022 (P1) |
|---|---|
| P2 — Writer-aware CNN–PHMM (2020) | FAST trích trực tiếp ở §3.1 và §4.2 để kế thừa recognizer writer-independent và chiến lược huấn luyện. §4.2.2 dẫn lại cho thí nghiệm đối chứng writer code. |
| P3 — Hybrid NN–HMM (2018) | FAST trích trực tiếp ở §2.1 khi mô tả HMM cho dòng chữ và dùng GMM–HMM để sinh nhãn state theo frame. |
| P8 — CASIA-HWDB (2011), P9 — ICDAR 2013 | FAST trích cả hai trực tiếp ở §4.1 để xác định dữ liệu huấn luyện và tập đánh giá. |
| P4 — Parsimonious HMMs (2018) | Trích dẫn gián tiếp qua P2, tài liệu số 30. |
| P5–P7 và P10 | Trích dẫn gián tiếp qua P3, tài liệu số 20, 28–30 và 21. |
| Yin et al. — Transcript Mapping (2013) | Nguồn bổ sung độc lập để đối chiếu số dòng train CASIA ở §3.1. Đây là công trình riêng với báo cáo ICDAR 2013 (P9). |

### 15.2. Danh mục tài liệu

- **P1:** Z.-R. Wang and J. Du, *Fast writer adaptation with style extractor network for handwritten text recognition*, Neural Networks 147, 42–52, 2022. <https://doi.org/10.1016/j.neunet.2021.12.002>. Local PDF in requirements/project. Fig. 4 (p.47), Fig. 5 and Eq.14–22 (pp.47–48), §4.1/Table 2 (p.48), §4.2/Tables 4–5 (p.49), §4.2.1–2/Fig.7–9 (pp.50–51).
- **P2:** Z.-R. Wang, J. Du, J.-M. Wang, *Writer-aware CNN for parsimonious HMM-based offline handwritten Chinese text recognition*, Pattern Recognition 100, 107102, 2020. <https://sprateam-ustc.github.io/Publications/ZiRui2019.pdf>. §4.2–4.3, §5.2.1, §5.3, §5.4/Table 8.
- **P3:** Z.-R. Wang et al., *A comprehensive study of hybrid neural network hidden Markov model for offline handwritten Chinese text recognition*, IJDAR, 2018. <https://sprateam-ustc.github.io/Publications/wang_journal_IJDAR.pdf>. §3–4, §6.1.
- **P4:** W. Wang, J. Du, Z.-R. Wang, *Parsimonious HMMs for Offline Handwritten Chinese Text Recognition*, 2018. <https://arxiv.org/pdf/1808.04138>. Algorithm 1, state tying in §III and GMM experiments in §IV.
- **P5:** J. Du et al., *Deep Neural Network based Hidden Markov Model for Offline Handwritten Chinese Text Recognition*, 2016 (P3 ref. 20). <https://sprateam-ustc.github.io/Publications/zirui2016icpr.pdf>. §III, §IV-A/Fig. 3 and §VI.
- **P6:** C.-L. Liu et al., *Handwritten digit recognition: benchmarking of state-of-the-art techniques*, 2003 (P3 ref. 28). <https://doi.org/10.1016/S0031-3203(03)00085-2>. Gradient decomposition, Fig. 6. See also Liu 2007 (P3 ref. 29), <https://doi.org/10.1109/TPAMI.2007.1090>.
- **P7:** Z.-L. Bai and Q. Huo, *A Study on the Use of 8-Directional Features for Online Handwritten Chinese Character Recognition*, 2005 (P3 ref. 30). <https://hub.hku.hk/bitstream/10722/53608/1/122264.pdf>. §2.4, Eqs. 6–7.
- **P8:** C.-L. Liu et al., *CASIA Online and Offline Chinese Handwriting Databases*, 2011 (P1 dataset citation). <https://nlpr.ia.ac.cn/databases/download/ICDAR2011-CASIA%20databases.pdf>. See also [official partitions](https://nlpr.ia.ac.cn/databases/handwriting/home.html) and [offline file formats](https://nlpr.ia.ac.cn/databases/handwriting/Offline_database.html).
- **P9:** F. Yin et al., *ICDAR 2013 Chinese Handwriting Recognition Competition*, 2013 (P3 ref. 4 and P2 ref. 9). <https://doi.org/10.1109/ICDAR.2013.218>. Table 1 and §II-C.
- **P10:** Z.-R. Wang et al., *Deep Convolutional Neural Network Based Hidden Markov Model for Offline Handwritten Chinese Text Recognition*, 2017 (P3 ref. 21). <https://sprateam-ustc.github.io/Publications/ACPR17-1.pdf>. §II and Table I.
- **CASIA training-line count:** F. Yin, Q.-F. Wang and C.-L. Liu, *Transcript mapping for handwritten Chinese documents by integrating character recognition model and geometric context*, 2013. <https://nlpr.ia.ac.cn/2013papers/gjkw/gk34.pdf>. §6.1.
- **Author repository:** <https://github.com/Wukong90/Fast-Writer-Adaptation> (public IAM pipeline; not evidence of HCTR-specific defaults).
- **CASIA:** <https://nlpr.ia.ac.cn/databases/handwriting/Download.html>.
- **Kaldi (toolkit reference only):** <https://github.com/kaldi-asr/kaldi>; do not substitute ASR recipe for HCTR method.
- **Lab 03:** local `Lab03.pdf`, §3.3–3.4; reproduction/comparable evaluation, new dataset evaluation and contribution requirement.

**Final instruction to coding agent:** Reconcile the spec with the repo and [Chinese training audit](CHINESE_TRAINING_AUDIT.md). Plan the dependencies and implement stage by stage. Record the source tags, the R choices used and the U items still open for each run.

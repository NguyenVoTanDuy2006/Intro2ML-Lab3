# FAST tiếng Trung: thí nghiệm và checklist train

Tài liệu này tóm tắt các thí nghiệm HCTR tiếng Trung trong FAST và phân biệt chúng với nhánh HETR tiếng Anh trên IAM.

## Dữ liệu và đánh giá

- Paper dùng các bộ ký tự rời CASIA-HWDB1.0–1.2 và tập train văn bản CASIA-HWDB2.0–2.2.
- ICDAR 2013 Offline Text là tập đánh giá cuối, không dùng để fit, chọn checkpoint hay tune decoder.
- Paper không liệt kê manifest từng mẫu/writer. Cách dùng partition HWDB1.0–1.2 cần được ghi rõ trong run manifest; implementation hiện tại đưa cả phần `train` và `test` của HWDB1 vào training pool.
- Thí nghiệm IAM ở §4.3 là HETR tiếng Anh riêng, không thuộc checklist HCTR này.

## Model và vai trò

| Mã | Model/thành phần | Vai trò |
|---|---|---|
| **M0** | GMM–HMM | Mô hình thống kê khởi đầu, học emission/transition từ frame features. |
| **M1** | PHMM state tying | Tạo tied states và alignment dùng để huấn luyện recognizer neural. Kế tiếp M0. |
| **M2** | CNN–PHMM | Recognizer writer-independent và baseline OCR; huấn luyện trên frame labels từ M1. |
| **M3** | SEN | Mạng CNN–GRU dự đoán writer ID để học đặc trưng style; là đầu vào cho FAST, không phải recognizer độc lập. |
| **M4** | FAST: Without Global | FAST chỉ dùng local style. |
| **M5** | FAST: Connection 1 | FAST ghép global và local style theo Connection 1. |
| **M6** | FAST: Connection 2 | FAST ghép global và local style theo Connection 2. Cấu hình paper tốt nhất là `tau=3`. |
| **M7** | WCNN–PHMM writer-code adaptation | Phương pháp đối chứng tùy chọn với writer code. Paper đặt phần này ở §4.2.2/Fig. 9 trong nhánh CASIA tiếng Trung. |

**M0–M1 là các bước nền của pipeline; M2 là recognizer baseline. M4–M6 dùng lại checkpoint M2 và M3, thay đổi cách fusion và `tau`; chúng không phải 12 mạng độc lập train từ đầu.**

## Thí nghiệm tiếng Trung trong paper

| Thí nghiệm | Run ID | Model | Ý nghĩa |
|---|---|---|---|
| Writer-independent baseline | E00 | M0 → M1 → M2 | Baseline OCR; paper báo CER 9,17%. |
| SEN pretraining | E01 | M3 | Huấn luyện writer-ID/IDL để tạo style features; không đánh giá bằng CER như recognizer. |
| FAST ablation | E02–E13 | M4, M5, M6 × `tau={0,1,2,3}` | 12 cấu hình Table 5, dùng chung checkpoint M2/M3. M6 Connection 2, `tau=3` là E13, paper báo CER 8,71%. |
| FAST extended | E14 | M6 Connection 2, `tau=3` | Tiếp tục từ E13 đến tổng cộng 2 epoch; paper báo CER 8,51%. |
| Writer-code comparison | M7 / Fig. 9 | WCNN–PHMM + writer code | So sánh tùy chọn trong CASIA §4.2.2; không phải thí nghiệm IAM. |

Các CER trên là mốc paper, không phải tiêu chí phải đạt trong pilot. Chỉ đánh giá ICDAR sau khi đã khóa model, checkpoint và decoder.

## Cần train những model nào?

### Cốt lõi để tái hiện baseline và kết quả FAST chính

1. **M0 → M1:** GMM–HMM, PHMM state tying và alignment.
2. **M2:** CNN–PHMM baseline, dùng alignment từ M1.
3. **M3:** SEN writer-ID pretraining. Có thể chạy song song với M2 sau khi manifest sẵn sàng.
4. **M6, Connection 2, `tau=3`:** chạy E13 một epoch.
5. **E14:** resume từ E13 để đạt tổng cộng hai epoch.
6. Đánh giá M2 và FAST đã khóa trên ICDAR 2013.

Như vậy, checklist cốt lõi gồm **M0, M1, M2, M3 và M6**. E14 là lần tiếp tục huấn luyện M6, không phải kiến trúc mới.

### Nếu muốn tái hiện toàn bộ Table 5

- Chạy đủ **12 cấu hình** M4/M5/M6 với `tau=0,1,2,3`.
- E13 đã là một trong 12 cấu hình; E14 tiếp tục từ E13 và được báo cáo riêng.
- Dùng đúng cùng checkpoint gốc M2/M3, split và protocol cho các ablation.

### Tùy chọn

- **M7:** triển khai writer-code comparison ở §4.2.2/Fig. 9 nếu muốn tái hiện thêm phép so sánh này. M7 cần M2/PHMM đã train; đây không phải điều kiện để chạy FAST Table 5.
- **IAM/HETR:** nằm ở §4.3, dùng dữ liệu IAM và kiến trúc/thí nghiệm tiếng Anh riêng; không cần cho kết quả HCTR tiếng Trung.

## Checklist theo notebook

- [ ] **Notebook 01 — Prepare CASIA:** chọn `PROFILE=full`, đọc toàn bộ GNT/DGRL và tạo vocabulary, writer map, manifest cho từng stage. Kiểm tra coverage và đường dẫn artifact.
- [ ] **Pilot trước train full:** pilot M0/M1 trên lát cắt đại diện; kiểm tra likelihood/occupancy, state map, alignment, dev decode và thời gian/RAM/đĩa. Chỉ full-train sau khi pilot report được duyệt.
- [ ] **Notebook 02 — M0/M1:** train GMM–HMM, PHMM state tying, forced alignment và dev decoding.
- [ ] **Notebook 03 — M2:** train CNN–PHMM baseline và lưu checkpoint/đánh giá dev.
- [ ] **Notebook 04 — M3:** train SEN, lưu writer map, encoder và checkpoint.
- [ ] **Notebook 05 — M6:** chạy E13 (`Connection 2`, `tau=3`), sau đó resume thành E14 nếu theo kết quả extended.
- [ ] **Notebook 06 — Evaluation:** khóa checkpoint và decoder trước khi tính CER trên ICDAR 2013.
- [ ] **Ablation tùy chọn:** hoàn thành 12 cấu hình M4/M5/M6 × `tau`.
- [ ] **M7 tùy chọn:** chạy writer-code comparison CASIA riêng với protocol support/query cố định.

## Phân biệt các khái niệm

- **M0–M7** là mã model/thành phần hoặc phương pháp adaptation.
- **E00–E14** là run ID cho baseline, SEN, ablation và extended training.
- **Notebook 01** chỉ chuẩn bị dữ liệu; `PROFILE=full` không đồng nghĩa full model training.
- **Notebook 02–06** huấn luyện/evaluate model. Full training vẫn cần pilot report được duyệt.

## Nguồn trong repo

- [FAST Chinese reproduction spec](FAST_Chinese_Reproduction_spec.md), đặc biệt §4.1–4.2, §8–10.
- [Chinese training audit](CHINESE_TRAINING_AUDIT.md), phần “Dữ liệu và đánh giá”, “Mạng nhận dạng chính” và “SEN pretraining và adaptation”.
- Paper FAST: `requirement/Fast writer adaptation with style extractor network for handwritten text recognition.pdf`, §4.1–4.3, Table 5 và Fig. 9.

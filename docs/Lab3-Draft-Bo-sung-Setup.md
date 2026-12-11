# Bản nháp bổ sung báo cáo Lab 3

Ba đoạn LaTeX đề xuất cho `report/sections/setup.tex`.

## 1. Sau bảng thiết lập OCR/SEN, trước “Chỉ số đánh giá”

```latex
\subsubsection{Huấn luyện và chọn checkpoint M4}

Hai lượt huấn luyện M4 ban đầu khởi tạo từ M3 (epoch 222) và SEN
(epoch 338). Để tạo các checkpoint dùng trong benchmark, nhóm nạp lại
trọng số \texttt{best.pt} của chính từng biến thể ở epoch ghi trong
Bảng~\ref{tab:m4_checkpoint_selection}, rồi khởi tạo lại optimizer và
trạng thái sinh số ngẫu nhiên. Nhóm hiệu chỉnh thống kê của ba lớp BatchNorm
nhận bias phong cách khi chấm lại checkpoint khởi đầu và trước mỗi lần
chấm Validation1 sau một epoch. Bước hiệu chỉnh dùng $64\times8$ ảnh có
áp dụng augmentation từ tập huấn luyện IAM, với seed 123. Sau khi chấm,
nhóm khôi phục thống kê trước hiệu chỉnh để tiếp tục huấn luyện và lưu
thống kê đã hiệu chỉnh vào \texttt{best.pt} khi checkpoint được chọn.

\begin{table}[t]
\caption{Huấn luyện và chọn checkpoint M4 trên Validation1}
\label{tab:m4_checkpoint_selection}
\centering
\footnotesize
\begin{tabularx}{\columnwidth}{@{}lXXXr@{}}
\toprule
Biến thể & Nạp trọng số & Optimizer & Hiệu chỉnh BN & Epoch chọn \\
\midrule
M4-global & \texttt{best.pt}, epoch 119 & RMSProp mới, $0{,}0005$ &
Trước mỗi lần chấm & 334 \\
M4-local & \texttt{best.pt}, epoch 19 & RMSProp mới, $0{,}0005$ &
Trước mỗi lần chấm & 356 \\
\bottomrule
\end{tabularx}
\end{table}

Nhóm chọn checkpoint theo CER thấp nhất trên Validation1, rồi xét WER
thấp hơn và epoch sớm hơn nếu hòa. CER Validation1 của hai checkpoint
được chọn lần lượt là $4{,}42\%$ và $4{,}45\%$. Tệp
\path{output/checkpoints/M4/} chứa manifest của từng biến thể, ghi nguồn trọng số, cấu hình
hiệu chỉnh, epoch được chọn và SHA-256 trùng với manifest benchmark IAM
và CVL. Notebook \texttt{train-fwa.ipynb} tại commit \texttt{ea8aec3}
thiếu bước hiệu chỉnh này, nên riêng notebook đó chưa đủ để lặp lại hai
lượt huấn luyện cuối.

Phép chẩn đoán ở Mục~\ref{sec:difficulties} ghi nhận CER Validation1
giảm từ $18{,}57\%$ xuống $4{,}76\%$ khi hiệu chỉnh checkpoint
M4-global \texttt{last326}. Benchmark IAM và CVL dùng hai tệp
\texttt{best.pt} ở epoch 334 và 356.
```

## 2. Sau bảng split CVL, trước “Cấu hình và môi trường đánh giá”

```latex
\subsubsection{Tạo danh sách ảnh và phiên âm đánh giá}

Nhóm giữ ảnh \texttt{line} của CVL 1.1 từ cả \texttt{trainset} và
\texttt{testset} khi xác định được một vùng phiên âm cho dòng. Nhóm loại
đoạn \emph{Faust} tiếng Đức theo mã văn bản 6 trong ID mẫu. Mã \path{data/newDataset/build_manifest.py}
lấy ID dòng từ tên ảnh và bỏ chỉ số dòng cuối để tìm ID trang. Trong tệp
PAGE XML của trang, mã tìm vùng dòng có cùng ID với ảnh, lấy thuộc tính
\texttt{text} của các vùng từ theo thứ tự XML và nối chúng bằng một dấu
cách. Phép chấm chính đọc nguyên chuỗi \texttt{plain\_text} trong manifest,
giữ chữ hoa, chữ thường, dấu câu và dấu phụ. Phép chuẩn hóa dấu câu ở mục
chỉ số đánh giá được thực hiện riêng sau khi có dự đoán.

Danh sách đã lưu tại \path{output/benchmark/CVL/eligible_samples.csv.gz}.
Khi tái chấm, lọc \texttt{source\_id=CVL-1.1} và
\texttt{sample\_type=line}, lấy ảnh theo \texttt{image\_path}, rồi ghép
dự đoán với \texttt{reference\_text} bằng \texttt{sample\_key} cho từng
mô hình. Danh sách này có $1\,396 + 9\,584 = 10\,980$ dòng,
$470\,842$ ký tự kể cả dấu cách và $84\,514$ từ khi tách bằng khoảng trắng.
```

## 3. Sau đoạn checkpoint v13, trước “Tính lại số liệu từ dự đoán”

```latex
\begin{table*}[t]
\caption{Cách tái tạo các bảng kết quả}
\label{tab:reproduce_results}
\centering
\footnotesize
\begin{tabularx}{\textwidth}{@{}p{.16\textwidth}XXX@{}}
\toprule
Kết quả & Đầu vào & Notebook hoặc script & Đầu ra để đối chiếu \\
\midrule
CER/WER trên IAM test &
IAM test sau lọc và năm checkpoint IAM v13 &
\path{notebook/HETR/benchmark-iam-ocr.ipynb} với \texttt{MODE="benchmark"} &
\path{output/benchmark/IAM/summary.csv}, $1\,480$ dòng mỗi mô hình. \\
\addlinespace
CER/WER trên ảnh dòng CVL &
Gói CVL, danh sách mẫu đã lưu và cùng năm checkpoint IAM v13 &
\texttt{benchmark-\allowbreak handwriting-\allowbreak collection.ipynb} mô tả quy trình tham khảo.
Để kiểm tra lại bảng từ dự đoán đã lưu, lọc nhóm \texttt{CVL-1.1/line} và tổng hợp theo mô hình. &
\path{output/benchmark/CVL/summary_line.csv}, $10\,980$ dòng mỗi mô hình. \\
\addlinespace
Phân tích lỗi và khoảng bootstrap &
Dự đoán IAM và CVL đã lưu cùng \texttt{forms.txt} của IAM &
\path{report/analysis/make_results.py} với \texttt{--stats-only} và \texttt{--iam-forms} &
CER/WER, thống kê lỗi và khoảng bootstrap dùng trong mục Kết quả. \\
\bottomrule
\end{tabularx}
\end{table*}

Phiên CVL trên Kaggle đọc ảnh từ gói đã tiền xử lý \texttt{cvl-prepared}.
Notebook tham khảo trong bảng xử lý bộ sưu tập CVL và WashingtonDB. Nhóm tìm
được bản cục bộ của hai notebook chuyên cho CVL, nhưng chưa đối chiếu đầy đủ
với bản xuất của phiên Kaggle hoặc lưu chúng tại commit được dẫn ở trên.
Phiên CVL được đánh dấu \texttt{incomplete} ở bước tổng hợp vì mã yêu cầu
20 hàng theo nhóm, trong khi 5 mô hình và 2 loại ảnh (dòng và từ) tạo 10 hàng.
Tệp \path{output/benchmark/CVL/predictions.csv.partial.gz} chứa đủ
$477\,470$ dự đoán, gồm $54\,900$ dự đoán ảnh dòng. Nhóm khôi phục
\texttt{summary\_line.csv} trên CPU bằng cách cộng số lỗi và số đơn vị
tham chiếu theo mô hình trên nhóm ảnh dòng, rồi tính CER/WER theo
phương trình~\eqref{eq:error_rate}.
```

## Nguồn và phạm vi kiểm chứng

- [Manifest M4-global](../output/checkpoints/M4/global/run_manifest.json), [manifest M4-local](../output/checkpoints/M4/local/run_manifest.json), [bảng IAM test](../output/benchmark/IAM/summary.csv) và [mục Khó khăn](../report/sections/difficulties.tex). Hai epoch và SHA-256 của checkpoint benchmark khớp hồ sơ IAM và CVL. Thứ tự hiệu chỉnh và khôi phục BatchNorm được đối chiếu với mã worker Python trong các bản xuất cục bộ của hai lượt train. Notebook train-fwa tại commit được dẫn chưa có bước này.
- [Mã dựng manifest](../data/newDataset/build_manifest.py), [chính sách phiên âm](../output/benchmark/CVL/reference_policy.json), [danh sách mẫu](../output/benchmark/CVL/eligible_samples.csv.gz) và [bảng CVL](../output/benchmark/CVL/summary_line.csv). Agent đã đối chiếu toàn bộ khóa và phiên âm với cây ảnh/XML cục bộ có sẵn. Chưa dựng lại gói Kaggle từ ZIP gốc hoặc đối chiếu toàn bộ notebook cục bộ với phiên bản đã chạy.
- [Manifest phiên CVL](../output/benchmark/CVL/run_manifest.json), [bản ghi lỗi](../output/benchmark/CVL/failure_report.json) và [script thống kê](../report/analysis/make_results.py). Agent đã chạy lại thống kê trên dự đoán lưu sẵn bằng CPU. Cặp CER chẩn đoán của last326 được dẫn từ mục Khó khăn hiện có.

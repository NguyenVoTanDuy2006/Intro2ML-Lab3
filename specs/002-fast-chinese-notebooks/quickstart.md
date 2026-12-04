# Quickstart — Kiểm tra notebook và chạy pilot

Các lệnh dưới đây áp dụng khi các notebook và modules trong [plan](plan.md) đã được implement. Các bước dừng ở preflight và pilot.

## Prerequisites

- Local: chạy từ repo root với `uv sync --extra chinese-notebooks`. Extra `chinese-neural` khai báo PyTorch riêng; để chạy test neural CPU local, cài wheel CPU bằng `uv pip install --python .venv/bin/python --torch-backend=cpu torch`. Kaggle dùng PyTorch/CUDA đã có trong runtime.
- Kaggle: dùng CLI profile `nvtd` (Kaggle owner slug `nvtd1796`), nhập `.ipynb` cần chạy và gắn Dataset `nvtd1796/fast-chinese-source` theo version đã ghi. Notebook tự bung ZIP source dưới `/kaggle/working/fast-chinese-source` hoặc nhận `LAB3_SOURCE_ROOT`. Gắn CASIA riêng và đặt `data_root` tới thư mục chứa các nhóm HWDB hoặc thư mục bọc `raw/`; Notebook 01 tự nhận mount đã dùng `/kaggle/input/datasets/nvtd1796/casia-hwdb-offline-archives/raw`. CASIA có thể ở dạng ZIP hoặc file `.gnt`/`.dgrl` đã bung; không cần giải nén corpus thêm. Dùng `/kaggle/working/chinese/` cho output và ghi rõ `input_artifacts` của các stage trước.
- Kiểm tra phiên bản Python, NumPy, SciPy, Pillow, torch/CUDA, thiết bị, dung lượng cache và storage. Giữ ICDAR đóng khi chọn model hoặc config.

## Smoke và preflight

```bash
uv run python -m unittest discover -s tests/chinese -p 'test_*.py'
uv run python -m compileall src/lab3/chinese

mkdir -p artifacts/chinese/smoke/notebooks
LAB3_MODE=smoke LAB3_CASIA_ROOT="$PWD/data" \
  uv run jupyter nbconvert --to notebook --execute \
  --output-dir artifacts/chinese/smoke/notebooks \
  notebook/chinese/01_prepare_casia.ipynb
```

Với các notebook tiếp theo nhập artifact path đã tạo hoặc chạy với profile rõ ràng trong một cell cấu hình. Fixture synthetic dùng được cho math/decoder và smoke neural. Kết quả smoke không dùng làm bằng chứng full coverage.

| Kiểm tra | Expected |
|---|---|
| Parser và frame plan | Byte/encoding, inventory, split/source hợp lệ. Overlay tâm frame nhìn được. GMM feature và CNN crop có cùng indices, T và metadata. |
| HMM, tying và decoder | Fixture có ground-truth path cho likelihood/forward-backward, greedy merge trùng exhaustive, state path hợp lệ, CER đúng nếu chèn, xoá, thay hoặc prediction rỗng. |
| CNN và SEN | Shape, CE hữu hạn và backward. Kiểm một bước custom GRU theo Eqs. 10–13 với tensor cố định, invariance với padding. Thử scheduler ở nhiều lần vượt ngưỡng và resume. |
| FAST | 12 cấu hình đầy đủ forward/backward nhỏ. Zero adapters cho logits khớp M2. Backbone weights/BN giữ nguyên, gradient đi về SEN/adapter/fusion khi thích hợp. |
| Resume | Thử một run bị cắt ở committed step, resume và xác minh dữ liệu, counters và checkpoint. E13 → E14 giữ nguyên immutable contract và checkpoint epoch 1. |
| Preflight thực | Đọc mẫu thật, thử logical batch, ghi physical batch và peak memory mỗi GPU, xác minh artifact save/reload. M0/M1 thử read chunk, serialize stats và scorer ở subset nhỏ. |

## Pilot CASIA

1. **01.** Chọn `pilot` và seed 42. Giữ split OCR theo writer của spec. Chọn subset có vocabulary riêng và đa dạng độ dài dòng. Báo counts theo stage, chữ hiếm, 4 loại garbage và các writer ID trong manifest. Giữ dev slice cố định để so sánh.
2. **02.** Chạy `m0 → m1 → align → dev_decode`. Xuất CER cho hai HMM trên cùng dev line IDs. Kiểm frame coverage, likelihood, occupancy, duration histogram, short-gap saturation, edge ink overlap và file ghi nguyên nhân alignment failure. Lưu ảnh minh hoạ từ mẫu đã chọn. Đo runtime/RSS/scratch theo ít nhất hai kích thước subset tăng dần.
3. **03 và 04.** M2 nạp nhãn đã được kiểm tra. SEN chạy độc lập trên manifest 01. Đo frame count từ toàn manifest hoặc báo kích thước mẫu đo, vẽ LR dự kiến theo frames/images và ghi LR/IDL thực tế. Đánh giá trường hợp cần realignment hoặc scheduler alternative trên dev theo [research](research.md).
4. **05 và 06.** Chạy pilot `connection_2`, `tau=3`; save/resume từ epoch 1 lên epoch 2 có thể dùng subset nhỏ. Chạy 06 với `casia_dev`. Ghi throughput sau warmup, VRAM, artifact size, và estimate ma trận 13 lượt theo frame count/độ dài dòng thực. Chạy `three_point` trên dev nếu cần kiểm độ nhạy.
5. **07, tùy chọn.** Dùng support/query trên dev theo contract. Cùng query list đi qua M2, FAST và M7. Thử validator chặn giao giữa support và query.

### Điều kiện chấp nhận pilot

- Dev OCR không trùng canonical writer train. SEN dev chia theo sample ID và mọi class dev có ảnh train. Không có artifact train dùng ICDAR.
- **100%** alignment được xuất có đúng T và ID hợp lệ, tất cả state được bật có thống kê hữu hạn, reachability và occupancy thực. Tỷ lệ thành công tối thiểu **95%** trên subset pilot đã chốt trước khi chạy (mặc định R), mẫu số là tất cả các mẫu đủ điều kiện theo manifest, gồm các lỗi alignment. Ghi từng nhóm lỗi. Bất kỳ garbage role chưa có coverage phải được ghi trong pilot report và giải quyết trước khi xin full run.
- M0/M1 có CER hữu hạn trên cùng dev. CER 9,17% không phải điều kiện pass cho subset. Fixed alignment được ghi version và nhánh realignment (nếu chạy) có kết quả riêng.
- M2/M3/FAST có loss hữu hạn, checkpoint reload/resume được. Ghi LR trajectory SEN, freeze CNN/BN và gradient của FAST.
- Mỗi preflight profile ghi RAM/VRAM, dung lượng writable, peak sử dụng, số frame/dòng, wall time và ước lượng theo stage. Mặc định R dành **20% headroom** so với RAM, VRAM và storage khả dụng. Thời gian dự kiến nằm trong budget mỗi phiên hoặc đã chứng minh checkpoint/resume ở ranh giới phù hợp. Các ước lượng là dấu hiệu để quyết định khả năng mở rộng.
- Full HCTR cần gắn thêm inventory 7.360 lớp, 22.080 state có dữ liệu hỗ trợ và manifest 1.836 SEN IDs. Tổng hợp báo cáo pilot trước khi mở khoá run full hoặc final ICDAR.

## Bàn giao Dataset Kaggle

Sau khi ZIP qua kiểm tra cục bộ từ bản giải nén, phát hành thư mục staging bằng Kaggle CLI với profile `nvtd` (owner `nvtd1796`). Chọn một lệnh phù hợp với trạng thái Dataset. [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md)

```bash
kaggle datasets create -p dist/kaggle/fast-chinese-source
# Với Dataset đã tồn tại
kaggle datasets version -p dist/kaggle/fast-chinese-source -m "Update FAST Chinese notebooks and code"
```

Ghi lại version sau khi Kaggle xử lý xong. Gắn đúng version và chạy smoke để xác nhận Notebook đọc được source Python và config. Kaggle có thể bung ZIP source thành nested folder; bootstrap của notebook 01–06 dò nested layout và ZIP chưa bung. Version 2 hiện đã sẵn sàng.

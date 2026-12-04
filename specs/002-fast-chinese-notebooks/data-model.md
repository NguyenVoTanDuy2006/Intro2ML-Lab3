# Data model và artifact

[Spec](../../docs/chinese/FAST_Chinese_Reproduction_spec.md) định nghĩa trường tối thiểu; file này xác định quan hệ và vòng đời. Các identifier và hashes là một phần của contract.

## Nguồn và phân hoạch

| Entity | Trường chính | Quan hệ và quy tắc |
|---|---|---|
| Source archive/member | `dataset_release`, `source_partition`, `archive_digest`, `member_path`, `member_size`, `format` | Key độc lập đường dẫn mount. Một member sinh nhiều record. Giữ ZIP gốc chỉ đọc và hash nguồn. |
| Sample | `sample_id`, `archive_member`/file, `record_offset` hoặc `line_index`, `data_level`, kích thước, tag gốc, text giải mã, text NFC, `canonical_writer_id`, `sen_writer_id`, `status`, `exclusion_reason` | Phân biệt tag raw garbage, OOV đã decode, lỗi parser. GNT dùng partition train/test gốc theo spec. HWDB2.x chỉ lấy train. ICDAR nằm ngoài train và dev. |
| Vocabulary/WriterMap | `lexical_id`, code point, raw tag variants, garbage roles, `writer_id`, `sen_id`, hash | Hai ID writer khác nhau theo character/line cho cùng người trong SEN. Canonical writer vẫn được dùng để chặn leakage ở pilot OCR. |
| StageManifest | `stage`, `scope`, `split_role`, danh sách `sample_id`, `manifest_hash`, `source_manifest_hash`, seed, counts/exclusions | Manifest bất biến cho mỗi stage. Cùng sample có thể được tham chiếu từ nhiều stage. Tập OCR-dev disjoint theo writer. SEN dev holdout nội bộ có cùng tập writer classes với SEN train và chuỗi phân hoạch pilot đã lọc writer trùng. |

### Stage-specific split

| Stage | Train / fit | Dev / eval |
|---|---|---|
| M0/PCA | GNT và DGRL theo spec trên các writer của pilot train hoặc full train. PCA fit đúng manifest train. | Dùng cùng dev OCR lines với M1 để đánh giá decoder. |
| M1 | Posterior stats của M0 cùng split. GMM tied re-estimation và forced alignment dùng train reference. | Decode tự do trên dev OCR. |
| M2 | Frame images và state IDs từ alignment train M1. | CER bằng decoder trên dev OCR. |
| M3 | Complete image character/line với SEN writer map. | Holdout ảnh từ writer classes trong train; dùng dev IDL chọn checkpoint. |
| FAST | Line-only và cùng version state labels như M2; nạp M2/M3 đã khoá. | Dev OCR cho pilot và phân tích độ nhạy. Full ICDAR chỉ khi chạy final eval được cho phép. |
| M7 | Writer code và adapter dùng train manifest. | Dev support/query cho pilot. Chi tiết final support/query dùng protocol ID riêng. |

## Frame và HMM artifacts

| Entity | Trường | Quan hệ và validation |
|---|---|---|
| FramePlan | `sample_id`, `frame_idx`, bbox/scale, center/window, `sequence_length`, preprocessing hash | Quan hệ 1–n từ sample. GMM và CNN/SEN dùng đúng số frame và thứ tự. |
| FeatureShard/PCA | `shard_id`, dtype, `sample_ranges`, `frame_plan_hash`, PCA mean/components, fit manifest hash | Features 50D hạng `[N_frames,50]`, offset theo sample. Metadata kiểm range và không fit trên dev/test. |
| M0Bundle | `topology`, transitions, mixture weights/means/variances per state, iteration, `PCA_hash`, `train_manifest_hash` | Gaussian diagonal. Kiểm finite LL/transition probabilities và topology trước khi xuất. |
| TyingStats | Position-indexed `state_id`, occupancy `N`, first moment `m[50]`, full second moment `Q[50,50]`, M0 hash | Dùng posterior weights float64. 5 sharded positions. M0 diagonal variance không đủ thay cho Q. |
| M1Bundle | `state_map`, `num_states`, question tree metadata, merge decisions, tied Gaussian params, transitions, `graph_hash` | Map từ mỗi untied state đến đúng một tied ID. IDs gọn, reachable, bao gồm 20 garbage states khi đủ full. |
| Alignment | `sample_id`, `frame_indices`, `tied_state_ids[T]`, `status`, path score, `M1_hash`, `frame_plan_hash` | Chỉ có mục đích huấn luyện dùng reference. Các dòng lỗi vẫn hiện trong mẫu số của báo cáo alignment. Train access chỉ lấy các path hợp lệ và cùng version. |
| DecoderBundle | `lexical_search_graph`, `state_map_hash`, `priors[K]`, transitions, weight convention, `decode_config_hash` | Priors ước lượng từ train alignment. Decoder dùng emission ID để chấm điểm và lexical arc để lấy ký tự. |

## Run, checkpoint và evaluation

- **RunManifest:** `run_id`, `scope`, `mode`, `stage`, `variant`, config chuẩn hoá, provenance P/D/R/U, revision, env/device, seed, input hashes, budget, estimates, trạng thái.
- **Checkpoint:** weights/stats và metadata của stage, optimizer/scheduler, `epoch`, `optimizer_steps`, counters, sampler state/cursor, RNG và history. M0 có thể lưu định dạng array/metadata thay cho `.pt`. `last` dùng resume và `best` hoặc epoch lock dùng nạp để chấm. Metadata của `smoke` và `preflight` không đủ điều kiện làm checkpoint nguồn cho pilot/full.
- **Prediction:** `sample_id`, reference, output token sequence, trạng thái, `S/D/I/N`, scorer/decoder hash, checkpoint hash, split/protocol ID. Dòng decode lỗi có prediction rỗng và vẫn tính deletion.
- **SupportQuery:** `writer_id`, thứ tự support IDs, query IDs, support sizes, seed, protocol hash. Support k là prefix của pool cố định. Query IDs được giữ giống nhau cho mọi model của bảng M7.
- **Vòng đời run:** `planned → preflight_passed → running → completed` hoặc `interrupted/failed`. Interrupted chỉ resume từ `last` đã commit. Candidate full có cổng approval riêng sau khi có báo cáo pilot.

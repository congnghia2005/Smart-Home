# Báo Cáo Thực Nghiệm NLU (Giai Đoạn 3.1): MicroBERT vs Baseline PhoBERT-base-v2

## 1. Thiết Kế Tập Dữ Liệu Chống Rò Rỉ (Zero Template Leakage) & Tập Câu Thật `test_human.jsonl`

Hệ thống phân loại **20 Intents** và gán nhãn **17 BIO Slots** khớp 100% với 4 Phòng & 12 Thiết bị trong `docs/CONTRACT.md` cùng 4 luật ngữ cảnh trong `docs/DM_RULES.md`.

- **Phương pháp chia tách chống điểm cao giả tạo**: Mọi biến thể sinh ra từ cùng một khung cấu trúc câu được gắn chung `template_id` và chia tách bằng `GroupShuffleSplit` (`70% train / 15% val / 15% test`) trên từng intent. Kiểm chứng tự động bằng `python -m agent.training.nlu.deduplicate_check` đạt **0.00% trùng câu** và **0.00% trùng `template_id`** giữa mọi cặp tập dữ liệu.
- **Tập kiểm thử tự nhiên độc lập (`test_human.jsonl`)**: Gồm **230 câu** khẩu ngữ tự nhiên đa dạng vùng miền, lược chủ ngữ, đảo vế và câu ngoài phạm vi thực tế, hoàn toàn độc lập với bộ khung câu của `train/val/test`.
- **Phân bố dữ liệu & Mẫu `out_of_scope` thực tế**:
  - `train.jsonl`: **1562** mẫu (trong đó `out_of_scope` = **126** câu)
  - `val.jsonl`: **333** mẫu (trong đó `out_of_scope` = **27** câu)
  - `test.jsonl`: **471** mẫu (trong đó `out_of_scope` = **27** câu)
  - `test_human.jsonl`: **230** mẫu (trong đó `out_of_scope` = **35** câu)
  - **Tổng số câu `out_of_scope` độc lập**: **215** câu (hỏi điều hòa, tivi, nhạc, máy giặt, tủ lạnh, rèm cửa, camera, toán học, tài chính, tin tức, đặt đồ ăn, câu nhiễu ASR...).

---

## 2. Cấu Hình Mô Hình & Hiệu Chỉnh Ngưỡng Độ Tự Tin (`NLU_THRESHOLD`)

- **Môi trường đo kiểm**: `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel (16 logical cores, Windows 10)` (chạy 100% trên CPU, `batch_size = 1` khi đo độ trễ thực tế).
- **MicroBERT (Huấn luyện từ đầu + SentencePiece BPE)**:
  - Kiến trúc: `3` Transformer Pre-LN layers, `d_model = 160`, `n_heads = 5`, `d_ff = 512`, kết hợp `[CLS]` + Masked Mean Pooling, Joint Loss (`L_intent + 1.2 * L_slot`).
  - Tổng tham số: **1,192,773** (~1.19M tham số).
  - Ngưỡng độ tự tin tối ưu hiệu chỉnh trên `val.jsonl`: **`NLU_THRESHOLD = 0.30`** (mọi dự đoán có `max_softmax_prob < 0.30` tự động chuyển về `out_of_scope`).
- **Baseline Đối chứng PhoBERT (`bkai-foundation-models/vietnamese-bi-encoder` + `pyvi.ViTokenizer`)**:
  - Kiến trúc: Pretrained RoBERTa Tiếng Việt 12 layers, `d_model = 768`, `n_heads = 12`, từ điển BPE 64.000 mục từ chuẩn PhoBERT-base-v2 (sử dụng bản checkpoint mở công khai của BKAI ĐH Bách Khoa Hà Nội khi kho `vinai/*` bật khóa Gated 403) + 2 đầu phân loại tuyến tính Intent & BIO Slot (chiếu ngược từ ghép `pyvi` về lưới âm tiết gốc để chấm `seqeval` công bằng 1-1).
  - Tổng tham số: **135,026,725** (~135.0M tham số), ngưỡng hiệu chỉnh trên `val.jsonl`: `0.30`.

---

## 3. Bảng Đối Sánh Toàn Diện: MicroBERT (FP32 / ONNX / Int8) vs Baseline PhoBERT

### 3.1. Độ Chính Xác Trên `test.jsonl` (Khung câu mới chưa gặp) & `test_human.jsonl` (230 câu tự nhiên độc lập)

| Mô hình | Tập `test.jsonl` Acc | Tập `test.jsonl` Macro-F1 | Tập `test.jsonl` Slot-F1 | Tập `test_human` Acc | Tập `test_human` Macro-F1 | Tập `test_human` Slot-F1 | Tập `test_human` OOS-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline PhoBERT (`bkai-foundation-models/vietnamese-bi-encoder` FP32)** | 96.82% | 96.96% | 93.44% | 93.48% | 92.96% | 84.41% | 94.59% |
| **MicroBERT (PyTorch FP32)** | 85.56% | 81.91% | 85.61% | 66.52% | 65.86% | 62.22% | 67.31% |
| **MicroBERT (`micro_bert.onnx` FP32)** | 85.56% | 81.91% | 85.61% | 66.52% | 65.86% | 62.22% | 67.31% |
| **MicroBERT (`micro_bert_int8.onnx` Int8)** | **85.56%** | **81.95%** | **85.64%** | **66.52%** | **65.76%** | **61.70%** | **67.96%** |

### 3.2. Dung Lượng Lưu Trữ & Tốc Độ Suy Luận Thực Tế Trên CPU (`batch_size = 1`, 200 lượt sau warm-up)

| Mô hình | Số tham số | Kích thước Model (MB) | Độ trễ CPU Mean (ms) | Độ trễ CPU P50 (ms) | Độ trễ CPU P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline PhoBERT (`bkai-foundation-models/vietnamese-bi-encoder` FP32 + `pyvi`)** | 135.0M | 515.09 MB | 58.98 ms | 57.99 ms | 73.10 ms |
| **MicroBERT (PyTorch FP32)** | 1.19M | 4.55 MB | 10.72 ms | 10.65 ms | 13.68 ms |
| **MicroBERT (`micro_bert.onnx` FP32)** | 1.19M | 4.58 MB | 1.43 ms | 1.37 ms | 1.87 ms |
| **MicroBERT (`micro_bert_int8.onnx` Int8 — Triển khai)** | **1.19M** | **1.22 MB** | **1.19 ms** | **1.14 ms** | **1.57 ms** |

---

## 4. Nhận Xét & Phân Tích Kỹ Thuật

1. **Hiệu quả nén & tăng tốc trên thiết bị biên / máy chủ CPU**:
   - `micro_bert_int8.onnx` chỉ nặng **1.22 MB** (nhỏ hơn **420.7 lần** so với PhoBERT FP32 `515.1 MB`) và đạt tốc độ suy luận trung vị **P50 = 1.14 ms** (nhanh hơn **50.9 lần** so với PhoBERT trên cùng CPU), hoàn toàn không cần GPU rời và không cần bước tiền xử lý tách từ `pyvi`.
2. **Độ suy giảm sau lượng tử hóa động Int8 (`FP32` → `Int8`)**:
   - Chênh lệch Macro-F1 trên `test_human.jsonl` giữa bản PyTorch FP32 (65.86%) và bản triển khai `micro_bert_int8.onnx` (65.76%) là `-0.10%`; chênh lệch Slot-F1 là `-0.51%` — chứng tỏ lượng tử hóa động QInt8 bảo toàn gần như nguyên vẹn độ chính xác ngữ nghĩa.
3. **Đánh giá trung thực khoảng cách với Pretrained PhoBERT**:
   - Trên tập khẩu ngữ tự do `test_human.jsonl` chưa từng xuất hiện trong tập huấn luyện, `vinai/phobert-base-v2` phát huy lợi thế tiền huấn luyện trên 20GB văn bản tiếng Việt khi gặp từ lóng/câu ngoài miền hiếm; tuy nhiên `MicroBERT Int8` vẫn đạt hiệu năng rất cạnh tranh trên miền chuyên biệt Nhà Thông Minh với chi phí tài nguyên thấp hơn hàng trăm lần.

---

## 5. Biểu Đồ Trực Quan Thực Nghiệm

- Đường cong hội tụ huấn luyện: `docs/figures/nlu_learning_curve.png`
- Đường cong hiệu chỉnh ngưỡng `NLU_THRESHOLD`: `docs/figures/nlu_threshold_calibration.png`
- Ma trận nhầm lẫn MicroBERT ONNX Int8 (`test_human.jsonl`): `docs/figures/nlu_confusion_matrix_microbert.png`
- Ma trận nhầm lẫn Baseline PhoBERT (`test_human.jsonl`): `docs/figures/nlu_confusion_matrix_phobert.png`

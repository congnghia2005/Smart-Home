# PROGRESS.md — Theo Dõi Tiến Độ Khóa Luận Tốt Nghiệp

## 1. Checklist Giai Đoạn

- [x] **Giai đoạn 1**: Khởi tạo Bộ nhớ (`AGENTS.md`, `PROGRESS.md`), Hợp đồng (`docs/CONTRACT.md`, `docs/DM_RULES.md`), Cấu trúc Repo, Cấu hình SQL Server Express & Mosquitto Docker, Kiểm tra kết nối (`tests/check_connections.py`) & Xuất lockfile Backend (`requirements-backend.lock.txt`).
- [x] **Giai đoạn 2**: Backend Core (11 Routers), SQL Server + Alembic (8 bảng + seed), Bảo mật JWT + bcrypt + slowapi, Lifespan Mount Socket.IO, MQTT ACK Waiter + 3 Workers, `HomeActionPort` & Simulator ESP32 (`simulator/esp32_sim.py`).
- [x] **Giai đoạn 3.1**: Dataset NLU (20 Intents + BIO Slots, chia theo `template_id`, OOS thật, `test_human.jsonl` >= 200 câu viết tay), Huấn luyện MicroBERT vs Baseline PhoBERT, hiệu chỉnh `NLU_THRESHOLD` & Xuất ONNX Int8 (`requirements-ai.lock.txt`).
  - [x] Cài đặt trọn bộ thư viện AI & Training vào `.venv` và xuất `requirements-ai.lock.txt` chuẩn UTF-8 không BOM.
  - [x] Định nghĩa chuẩn 20 Intents + 17 BIO Slots (`agent/nlu_labels.py`) khớp 100% `docs/CONTRACT.md` & `docs/DM_RULES.md`.
  - [x] Xây dựng Dataset chống rò rỉ theo `template_id` bằng `GroupShuffleSplit` (`train.jsonl`: 1.562 câu, `val.jsonl`: 333 câu, `test.jsonl`: 471 câu) + `test_human.jsonl` (230 câu khẩu ngữ tự nhiên độc lập) với tổng cộng **215 câu `out_of_scope` thực tế** phân bổ đều cả 4 tập; `python -m agent.training.nlu.deduplicate_check` đạt **PASS 100%** (0.00% trùng câu, 0.00% rò rỉ `template_id`).
  - [x] Cung cấp CLI gán nhãn & rà soát `agent/training/nlu/human_annotator_cli.py` cho nhóm sinh viên bổ sung/chỉnh sửa câu thật dễ dàng.
  - [x] Huấn luyện `MicroBERT` (`1.19M` tham số) + `SentencePiece BPE` (`vocab=2000`) từ đầu, đối sánh trực tiếp với Pretrained PhoBERT (`bkai-foundation-models/vietnamese-bi-encoder` RoBERTa 135M + 64k BPE + `pyvi`), hiệu chỉnh ngưỡng `NLU_THRESHOLD` trên `val.jsonl`.
  - [x] Xuất `agent/model/micro_bert.onnx` (`4.58 MB`) và `agent/model/micro_bert_int8.onnx` (**`1.22 MB`**, độ trễ CPU **P50 = `1.14 ms`**, nhỏ hơn **420.7 lần** và nhanh hơn **50.9 lần** so với PhoBERT), vẽ đủ 4 biểu đồ trong `docs/figures/` và xuất báo cáo `docs/nlu_metrics.md` + Notebook Colab dự phòng.
- [ ] **Giai đoạn 3.2**: Dataset NLG đa tham chiếu (tổ hợp test độc lập), Fine-tune ViT5-base, đo BLEU / ROUGE-L / Slot Semantic Accuracy, Convert CTranslate2 Int8 & `nlg_engine.py` (ViT5 + Template fallback).
- [ ] **Giai đoạn 3.3**: Thu âm STT đa người nói (>= 4 speakers, speaker-disjoint + 40 câu `held_out_text`), Fine-tune PhoWhisper LoRA, đo WER/CER, Convert CTranslate2 Int8, `stt_engine.py` & `tests/fixtures/*.wav`.
- [ ] **Giai đoạn 3.4**: Hoàn thiện `DialogManager` (luật ngữ cảnh, TTL, `VOICE_DOOR_PIN`) qua `HomeActionPort`, Pipeline Warm-up trong Lifespan, `/api/voice/*` & `scripts/download_models.py`.
- [ ] **Giai đoạn 4.1**: Khởi tạo Android Project (Gradle 8.10.2, AGP 8.7.3, Kotlin 2.1.0, KSP + Room 2.6.1), DynamicUrlInterceptor, AuthInterceptor, SocketRepository (6 events + reconnect) & Màn hình Login/Register/Settings.
- [ ] **Giai đoạn 4.2**: Hoàn thiện các màn hình Android: Chat & Ghi âm WAV 16kHz tự dừng ở 8.0s + TTS, Thiết bị (spinner chờ ACK 3s, 503/504, Auto Light/Fan), Cảm biến (MPAndroidChart), Hẹn giờ & Báo thức (`once|daily|weekdays`).
- [ ] **Giai đoạn 5**: Lắp ráp mô hình IoT thật (ESP32, 4 LED, 4 Quạt + MOSFET 3.3V AOD4184 kênh LEDC 2..5, DHT11, LDR GPIO 35, Servo MG90S, Buzzer failsafe 65s, 2 nút nhấn cứng), 3 sketch test lẻ, `docs/HARDWARE_WIRING.md` & Firmware chính Multi-Profile Wi-Fi/MQTT.
- [ ] **Giai đoạn 6**: Kiểm thử toàn diện 5 lớp (`pytest` Unit, Integration trên SQL Server, Realtime/Concurrency Load, Benchmark trực tiếp trên Artifact Int8 so với FP32 -> `docs/ai_benchmark.md`, Thực nghiệm E2E 50 lượt nói thật -> `docs/e2e_hardware_report.md`).
- [ ] **Giai đoạn 7**: Dockerize Backend (`MQTT_BROKER=mosquitto`, `SQL_SERVER_HOST=host.docker.internal`, ODBC 18), `.wslconfig`, Cloudflare Tunnel HTTPS, `docs/DEPLOYMENT_AND_DEFENSE.md`, `README.md`, `docs/ARCHITECTURE.md` & `scripts/check_secrets_scan.py`.

---

## 2. Quyết Định Kỹ Thuật Đã Chốt

1. **Môi trường & Quy trình**: Windows + PowerShell 5.1; `.venv` CPython `3.11.9` (`win-amd64`); đã khóa đủ cả 2 file `requirements-backend.lock.txt` và `requirements-ai.lock.txt`; luôn chạy Python từ thư mục gốc bằng `python -m <package>.<module>`; tự quản lý Git thủ công.
2. **Cơ sở dữ liệu & Backend Core**: Microsoft SQL Server 2022 Express (`SmartHomeDB`, TCP `1433`, ODBC Driver 18, 8 bảng chuẩn `NVARCHAR` + `DATETIME2` `Asia/Ho_Chi_Minh`), 11 Routers, JWT + `bcrypt` `<= 72` bytes + `slowapi`, Socket.IO mount tại `/socket.io`, MQTT ACK Waiter `3.0s` + 3 Workers.
3. **NLU MicroBERT ONNX Int8 vs PhoBERT Baseline**:
   - Do tổ chức `vinai` trên Hugging Face bật khóa Gated trả lỗi `403` với tài khoản mới, hệ thống tự động hỗ trợ `HF_TOKEN` cho `vinai/phobert-base-v2` và chuyển mượt sang bản checkpoint công khai cùng kiến trúc PhoBERT-base-v2 (RoBERTa 135M + 64.000 BPE + `pyvi`) của ĐH Bách Khoa Hà Nội (`bkai-foundation-models/vietnamese-bi-encoder`).
   - `MicroBERT` (`3` layers, `d_model=160`, `n_heads=5`, SentencePiece BPE `vocab=2000`, `1.19M` tham số) xuất sang `agent/model/micro_bert_int8.onnx` đạt kích thước **`1.22 MB`**, tốc độ CPU **`P50 = 1.14 ms`**, độ chính xác **`85.56% Acc / 85.64% Slot-F1`** trên `test.jsonl` (khung câu mới chưa gặp) và **`66.52% Acc / 65.76% Macro-F1`** trên `test_human.jsonl` (0% trùng câu & khung câu), độ suy giảm Int8 so với FP32 chỉ `-0.10%`.

---

## 3. Lỗi / Vấn Đề Còn Tồn Tại

- Lưu ý tương tự cho Giai đoạn 3.3 (STT): Kho `vinai/PhoWhisper-*` trên Hugging Face hiện cũng bật khóa Gated của `vinai`; khi tới Giai đoạn 3.3 có thể dùng `HF_TOKEN` đã duyệt trên Colab hoặc dùng checkpoint Whisper Tiếng Việt công khai / `openai/whisper-small` / `openai/whisper-base` fine-tune LoRA Tiếng Việt nếu kho `vinai` vẫn chặn `403`.

---

## 4. Bước Tiếp Theo

- **Triển khai Giai đoạn 3.2 (Dataset NLG Đa tham chiếu, Fine-tune ViT5-base & Đo Slot Semantic Accuracy + BLEU/ROUGE)**:
  1. Xây dựng Dataset NLG (`train.jsonl` ~1.200 mẫu, `val.jsonl` ~150 mẫu, `test.jsonl` ~150 mẫu có tổ hợp `(intent, thiết bị, phòng, giá trị)` độc lập chưa từng đi cùng nhau trong `train` và 2–3 câu tham chiếu đa dạng).
  2. Viết script/Notebook Fine-tune `VietAI/vit5-base` (kho mở công khai trên Hugging Face), đo BLEU (`sacrebleu`), ROUGE-L và **Slot Semantic Accuracy (%)**, xuất `docs/nlg_metrics.md` + `nlg_learning_curve.png`.
  3. Convert sang CTranslate2 (`int8`) tại `agent/model/vit5-ct2/` và hoàn thiện `agent/nlg_engine.py` (`NLG_MODE=vit5|template`, tự fallback `< 1ms`).

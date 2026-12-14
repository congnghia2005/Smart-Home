# PROGRESS.md — Theo Dõi Tiến Độ Khóa Luận Tốt Nghiệp

## 1. Checklist Giai Đoạn

- [x] **Giai đoạn 1**: Khởi tạo Bộ nhớ (`AGENTS.md`, `PROGRESS.md`), Hợp đồng (`docs/CONTRACT.md`, `docs/DM_RULES.md`), Cấu trúc Repo, Cấu hình SQL Server Express & Mosquitto Docker, Kiểm tra kết nối (`tests/check_connections.py`) & Xuất lockfile Backend (`requirements-backend.lock.txt`).
- [x] **Giai đoạn 2**: Backend Core (11 Routers), SQL Server + Alembic (8 bảng + seed), Bảo mật JWT + bcrypt + slowapi, Lifespan Mount Socket.IO, MQTT ACK Waiter + 3 Workers, `HomeActionPort` & Simulator ESP32 (`simulator/esp32_sim.py`).
  - [x] SQLAlchemy 2.0 + Alembic tạo đủ 8 bảng (`users`, `rooms`, `devices`, `device_history` có composite index `(device_id, timestamp)`, `schedules`, `alarms` với `repeat_mode` `once|daily|weekdays` & `last_triggered_date DATE`, `conversations`, `pending_suggestions`), dùng `NVARCHAR` và `DATETIME2` theo `Asia/Ho_Chi_Minh`.
  - [x] `init_db()` & `scripts/reset_db.py` tự động đảm bảo DB tồn tại và seed chuẩn 4 phòng, 12 thiết bị + tài khoản Admin từ `.env`.
  - [x] Bảo mật `bcrypt==4.0.1` (8–64 ký tự & `<= 72` bytes UTF-8), JWT, `REGISTER_INVITE_CODE`, `slowapi` rate-limit trên `/login` & `/register`, ẩn `/docs` khi `APP_ENV=production`, xác thực JWT bắt buộc khi kết nối Socket.IO (`/socket.io`).
  - [x] `backend/services/mqtt_service.py` theo dõi LWT `esp32_online` & `auto_modes`, chờ `threading.Event` ACK tối đa `3.0s` (trả `503 ESP32_OFFLINE` khi tắt simulator, `504 ESP32_ACK_TIMEOUT` khi quá hạn, `200 OK` sau khi commit SQL Server).
  - [x] `GET /api/weather/current` có offline fallback an toàn (`is_offline_fallback=True`), không crash 500 khi mất Internet.
  - [x] 3 background workers (`schedule_worker` 5s, `buzzer_alarm_worker` 15s bật Loa `id=12` + Đèn Phòng Ngủ `id=2` tự tắt sau 60s, `cleanup_worker` 24h).
  - [x] Tách biệt hoàn toàn `agent/ports.py` (`HomeActionPort`) + `agent/pipeline.py` và `backend/services/home_service.py` (`BackendHomeService`), không tạo phụ thuộc vòng.
  - [x] `simulator/esp32_sim.py` (`clean_session=True`, LWT, ACK kèm `req_id`, Manual Override, Auto Light/Fan hysteresis + cooldown 30s, failsafe Buzzer 65s, cảm biến 5s, phím tắt GPIO 23 & 27) và `tests/check_phase2.py` kiểm chứng **PASS 100%** (24/24 bài kiểm tra).
- [ ] **Giai đoạn 3.1**: Dataset NLU (20 Intents + BIO Slots, chia theo `template_id`, OOS thật, `test_human.jsonl` >= 200 câu viết tay), Huấn luyện MicroBERT vs Baseline PhoBERT, hiệu chỉnh `NLU_THRESHOLD` & Xuất ONNX Int8 (cài gói AI & xuất `requirements-ai.lock.txt`).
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

1. **Môi trường & Quy trình**: Windows + PowerShell 5.1; `.venv` CPython `3.11.9` (`win-amd64`); luôn kích hoạt `.\.venv\Scripts\Activate.ps1` và chạy Python từ thư mục gốc bằng `python -m <package>.<module>`; tự quản lý Git thủ công (không chạy lệnh `git`).
2. **Cơ sở dữ liệu**: Microsoft SQL Server 2022 Express (`SmartHomeDB`, TCP `1433`, ODBC Driver 18), `VNDateTime2` TypeDecorator tự động chuẩn hóa mọi mốc thời gian về `Asia/Ho_Chi_Minh` trên cột `DATETIME2(3)`, chuỗi tiếng Việt dùng `Unicode`/`UnicodeText` (`NVARCHAR`), `ensure_database_exists()` tự khởi tạo DB nếu chưa có.
3. **FastAPI + `slowapi` + Multipart WAV**: Không dùng `from __future__ import annotations` trong các module `backend/routers/*.py` để tránh xung đột `functools.wraps` của `@limiter.limit`; giải mã upload file WAV `multipart/form-data` tại `/api/voice/upload` bằng `email.parser.BytesParser` chuẩn Python 3.11 (kiểm tra `<= 5 MB` và `<= 10.5s`) nên không phát sinh phụ thuộc ngoài danh sách thư viện đã khóa.
4. **ASGI & Realtime**: Mount `socketio.ASGIApp` tại `/socket.io` bên dưới `backend.main:app`; luôn chạy Uvicorn `--workers 1`; các route DB và ACK viết bằng `def` đồng bộ; thread `paho-mqtt` (`CallbackAPIVersion.VERSION2`) emit 6 sự kiện Socket.IO qua `asyncio.run_coroutine_threadsafe`.
5. **Đồng bộ Phần cứng & An toàn**: ESP32 kết nối MQTT `clean_session=true` + LWT; chờ `threading.Event` theo `req_id` tối đa `ACK_TIMEOUT_SEC=3.0s` (`503` khi offline, `504` khi timeout, `200` khi nhận ACK); mở khóa Cửa Chính (`id=11`) bằng giọng nói/chat bắt buộc hỏi xác nhận kèm `VOICE_DOOR_PIN` 4 số và che `"****"` khi lưu `conversations`.

---

## 3. Lỗi / Vấn Đề Còn Tồn Tại

- Sau khi khởi động lại máy Windows, cần mở **Docker Desktop** để container `smarthome-mosquitto` chạy trên cổng `1883` trước khi bật Backend và Simulator.
- Gói thư viện AI (`requirements-train.txt` -> `requirements-ai.lock.txt`) sẽ được cài đặt ngay khi bước vào **Giai đoạn 3.1**.

---

## 4. Bước Tiếp Theo

- **Triển khai Giai đoạn 3.1 (Dataset NLU, Huấn luyện MicroBERT vs Baseline PhoBERT & Xuất ONNX Int8)**:
  1. Cài đặt nhóm thư viện AI vào `.venv` và xuất `requirements-ai.lock.txt`.
  2. Xây dựng bộ 20 Intents + BIO Slots, ~150–200 câu `out_of_scope` thực tế, chia tập `70% train / 15% val / 15% test` bằng `GroupShuffleSplit` theo `template_id`.
  3. Cung cấp công cụ nhập/kiểm tra `test_human.jsonl` (>= 200 câu thật do sinh viên và bạn bè viết tay) và `deduplicate_check.py`.
  4. Huấn luyện MicroBERT + SentencePiece, đối sánh Baseline `vinai/phobert-base-v2`, hiệu chỉnh `NLU_THRESHOLD`, xuất `docs/nlu_metrics.md` và `agent/model/micro_bert_int8.onnx`.

# PROGRESS.md — Theo Dõi Tiến Độ Khóa Luận Tốt Nghiệp

## 1. Checklist Giai Đoạn

- [x] **Giai đoạn 1**: Khởi tạo Bộ nhớ (`AGENTS.md`, `PROGRESS.md`), Hợp đồng (`docs/CONTRACT.md`, `docs/DM_RULES.md`), Cấu trúc Repo, Cấu hình SQL Server Express & Mosquitto Docker, Kiểm tra kết nối (`tests/check_connections.py`) & Xuất lockfile Backend (`requirements-backend.lock.txt`).
  - [x] Tạo `AGENTS.md`, `docs/CONTRACT.md`, `docs/DM_RULES.md`, `PROGRESS.md`, `docs/SETUP_PHASE1.md`.
  - [x] Tạo cây thư mục + `__init__.py`, `.gitignore`, `pytest.ini`, `.env.example`.
  - [x] Tạo `requirements-backend.txt`, `requirements-ai.txt`, `requirements-train.txt`.
  - [x] Tạo `.venv` từ CPython 3.11.9 chuẩn Windows (`win-amd64`), cài đặt `requirements-backend.txt` và xuất `requirements-backend.lock.txt` (UTF-8 không BOM).
  - [x] Tạo `docker-compose.yml`, `mosquitto/config/mosquitto.conf`, `mosquitto/config/pwfile`, `tests/check_connections.py`.
  - [x] Mở cổng TCP `1433` cho Microsoft SQL Server 2022 Express (`SmartHomeDB`), khởi chạy Mosquitto cổng `1883` có xác thực, chạy `python -m tests.check_connections` đạt **PASS 100%** cả hai dịch vụ.
- [ ] **Giai đoạn 2**: Backend Core (11 Routers), SQL Server + Alembic (8 bảng + seed), Bảo mật JWT + bcrypt + slowapi, Lifespan Mount Socket.IO, MQTT ACK Waiter + 3 Workers, `HomeActionPort` & Simulator ESP32 (`simulator/esp32_sim.py`).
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

1. **Môi trường & Quy trình**: Windows + PowerShell 5.1; `.venv` khởi tạo từ CPython `3.11.9` chuẩn Windows (`win-amd64` / MSVC); luôn kích hoạt `.\.venv\Scripts\Activate.ps1` và chạy Python từ thư mục gốc bằng `python -m <package>.<module>`; tự quản lý Git thủ công (không chạy lệnh `git`).
2. **Cơ sở dữ liệu**: Microsoft SQL Server 2022 Express (`16.0.1000.6 X64`, database `SmartHomeDB`, TCP port `1433`, ODBC Driver 18, `Encrypt=yes`, `TrustServerCertificate=yes`), chuỗi tiếng Việt dùng `NVARCHAR`, thời gian dùng `DATETIME2` múi giờ `Asia/Ho_Chi_Minh`. Không dùng SQLite ở Backend.
3. **Kiến trúc tách lớp**: `agent/` không được import `backend/`; giao tiếp một chiều qua `HomeActionPort` (`agent/ports.py`) được inject bởi `BackendHomeService` trong `lifespan`.
4. **ASGI & Realtime**: Mount `socketio.ASGIApp` vào `app.mount("/socket.io", ...)` để `backend.main:app` giữ nguyên vòng đời `lifespan` của FastAPI; luôn chạy Uvicorn `--workers 1`; các endpoint DB viết bằng `def` đồng bộ; thread `paho-mqtt` (`CallbackAPIVersion.VERSION2`) emit Socket.IO qua `asyncio.run_coroutine_threadsafe`.
5. **Đồng bộ Phần cứng & An toàn**: ESP32 kết nối MQTT với `clean_session=true` + LWT; các API điều khiển chờ `threading.Event` theo `req_id` tối đa `ACK_TIMEOUT_SEC=3.0s` (503 khi ESP32 offline, 504 khi quá hạn ACK); mở khóa Cửa Chính (`id=11`) bằng giọng nói/chat bắt buộc xác nhận kèm `VOICE_DOOR_PIN` 4 số; Buzzer (`id=12`) có failsafe phần cứng tự ngắt sau 65s.

---

## 3. Lỗi / Vấn Đề Còn Tồn Tại

- Lưu ý trên máy phát triển: Không gõ `python -m venv .venv` khi chưa kích hoạt `.venv` vì biến `PATH` gốc có `C:\msys64\ucrt64\bin\python.exe`.
- File `requirements-ai.lock.txt` sẽ được xuất ngay khi cài gói AI ở đầu Giai đoạn 3.1 (giữ `.venv` hiện tại gọn nhẹ để triển khai và kiểm thử nhanh Giai đoạn 2).

---

## 4. Bước Tiếp Theo

- **Triển khai Giai đoạn 2**:
  1. Xây dựng `backend/core/config.py`, `backend/core/database.py`, `backend/models/db_models.py` (8 bảng trên SQL Server), cấu hình Alembic migration đầu tiên, `init_db()` seed 4 phòng + 12 thiết bị + Admin từ `.env`, và `scripts/reset_db.py`.
  2. Xây dựng `backend/core/security.py` (`bcrypt==4.0.1` giới hạn 8–64 ký tự & `<= 72` bytes UTF-8, JWT), `slowapi` rate-limit, kiểm tra `REGISTER_INVITE_CODE`.
  3. Xây dựng `backend/services/mqtt_service.py` (LWT `esp32_online`, `auto_modes`, bộ đợi `threading.Event` chờ ACK 3.0s, cầu nối `run_coroutine_threadsafe` sang Socket.IO), 3 background workers (`schedule_worker`, `buzzer_alarm_worker`, `cleanup_worker`), `agent/ports.py` (`HomeActionPort`) & `backend/services/home_service.py` (`BackendHomeService`).
  4. Hoàn thiện đủ 11 nhóm Routers, mount Socket.IO dưới `backend/main.py` (`lifespan`), và viết `simulator/esp32_sim.py` để test điều khiển thực tế nhận HTTP `200` (có ACK) / `503` (tắt simulator).

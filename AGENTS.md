# AGENTS.md — Quy Tắc Kỹ Thuật & Bộ Nhớ Dự Án Nhà Thông Minh Tiếng Việt

Tài liệu này là quy chuẩn bắt buộc cho toàn bộ quá trình phát triển **Hệ thống Nhà Thông Minh điều khiển bằng giọng nói Tiếng Việt trên mô hình IoT thật** (Microsoft SQL Server + AI tự huấn luyện + Android + ESP32).

## 1. Quy Tắc Bất Khả Xâm Phạm

1. **Đọc tài liệu trước khi viết code**: Trước mọi phiên làm việc hoặc chỉnh sửa mã nguồn, bắt buộc đọc đầy đủ 4 file:
   - `AGENTS.md` (quy tắc kiến trúc, môi trường, phiên bản thư viện)
   - `PROGRESS.md` (trạng thái hiện tại, quyết định đã chốt, lỗi tồn đọng)
   - `docs/CONTRACT.md` (hợp đồng thiết bị, GPIO, MQTT, Socket.IO, REST API & ACK)
   - `docs/DM_RULES.md` (luật quản lý hội thoại đa lượt, ngữ cảnh, TTL, mã PIN mở cửa)
2. **Môi trường Hệ điều hành & Shell**:
   - Hệ điều hành: **Windows** + **Windows PowerShell** (PowerShell 5.1).
   - Chỉ sử dụng cú pháp Windows PowerShell chuẩn (không dùng `&&`, `||` hay tiện ích POSIX như `rm -rf`, `grep`, `head`, `tail`).
3. **Quản lý Git**:
   - Sinh viên tự quản lý Git hoàn toàn thủ công.
   - **TUYỆT ĐỐI KHÔNG chạy bất kỳ lệnh `git` nào** (`git init`, `git add`, `git commit`, `git status`, `git diff`, `git log`, `git checkout`, `git reset`...).
   - Chỉ được cập nhật `.gitignore` và liệt kê rõ danh sách file vừa tạo/sửa sau mỗi bước.
4. **Cách chạy Python duy nhất**:
   - Luôn đứng tại **thư mục gốc dự án** (`d:\Khoa_luan_tot_nghiep`) và chạy dưới dạng module:
     ```powershell
     python -m <package>.<module>
     ```
     Ví dụ:
     - `python -m tests.check_connections`
     - `python -m simulator.esp32_sim`
     - `python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 1`
     - `python -m pytest`
   - Mục đích: đảm bảo thư mục gốc luôn nằm trong `sys.path`, khớp 100% với import tuyệt đối (`from backend...`, `from agent...`).
   - Lưu ý trên máy Windows có cài MSYS2/MinGW: `.venv` bắt buộc khởi tạo từ **CPython 3.11 chuẩn Windows (`win_amd64` / MSVC)** (tuyệt đối không dùng `C:\msys64\ucrt64\bin\python.exe` vì không cài được wheel `win_amd64` của `pyodbc`, `torch`, `onnxruntime`, `ctranslate2`). Luôn kích hoạt `.\.venv\Scripts\Activate.ps1` hoặc gọi `.\.venv\Scripts\python.exe -m ...`.
5. **Database bắt buộc**:
   - Backend dùng **duy nhất Microsoft SQL Server** (SQL Server Express, TCP port `1433`).
   - **TUYỆT ĐỐI KHÔNG dùng SQLite ở Backend** (kể cả trong môi trường dev hay integration test của Backend).
6. **Chất lượng code, Bảo mật & Minh bạch**:
   - **Cấm tuyệt đối `except: pass`** hoặc nuốt ngoại lệ im lặng. Mọi khối `except` phải bắt đúng loại lỗi cụ thể, ghi log rõ nguyên nhân (không kèm secret) hoặc chuyển thành mã lỗi chuẩn theo `docs/CONTRACT.md`.
   - **Không in/log secret**: Không bao giờ in mật khẩu DB, mật khẩu MQTT, `JWT_SECRET_KEY`, `ADMIN_PASSWORD`, `REGISTER_INVITE_CODE`, `VOICE_DOOR_PIN` ra console, file log hay response API.
   - **Không hardcode**: Không hardcode địa chỉ IP, mật khẩu, API key hay đường dẫn tuyệt đối vào mã nguồn; mọi cấu hình nhạy cảm đọc từ `.env` (Backend/Python), `local.properties` / DataStore (Android), hoặc `secrets.h` (ESP32 — đã chặn trong `.gitignore`).
   - **Không tự cài thêm thư viện ngoài danh sách** khi chưa hỏi và được đồng ý.
   - **Khi gặp yêu cầu mơ hồ**: Phải hỏi lại xác nhận trước khi tự ý giả định.

---

## 2. Kiến Trúc Chống Phụ Thuộc Vòng (`agent/` vs `backend/`)

- Package `agent/` (gồm STT, NLU, Dialog Manager, NLG, Pipeline) **TUYỆT ĐỐI KHÔNG được `import backend`** dưới bất kỳ hình thức nào (kể cả import lười bên trong hàm).
- Mọi thao tác đọc trạng thái hoặc điều khiển thiết bị/hẹn giờ/báo thức từ AI được trừu tượng hóa qua interface `HomeActionPort` định nghĩa tại `agent/ports.py` (dùng `abc.ABC` / `Protocol` và kiểu dữ liệu thuần Python / dataclass).
- Tầng `backend/` hiện thực class `BackendHomeService(HomeActionPort)` tại `backend/services/home_service.py` (kết nối SQL Server + MQTT ACK Waiter) và truyền vào `SmartHomePipeline` / `DialogManager` thông qua **Dependency Injection** trong `lifespan` lúc khởi động ứng dụng.

```text
backend/main.py (lifespan)
   ├── khởi tạo BackendHomeService(HomeActionPort)
   └── truyền vào SmartHomePipeline(home_port=home_service)
          └── agent/dialog_manager.py chỉ gọi self.home_port.*
```

---

## 3. Chuẩn Kết Nối & Kiểu Dữ Liệu Microsoft SQL Server

- **Connection String chuẩn SQLAlchemy 2.0 + pyodbc**:
  ```text
  mssql+pyodbc://<USER>:<PASS>@<HOST>:<PORT>/<DB>?driver=ODBC+Driver+18+for+SQL+Server&Encrypt=yes&TrustServerCertificate=yes
  ```
  (Sử dụng `urllib.parse.quote_plus` hoặc `sqlalchemy.engine.URL.create("mssql+pyodbc", ...)` để escape ký tự đặc biệt trong mật khẩu an toàn).
- **Tiếng Việt có dấu**: Mọi cột văn bản tiếng Việt (tên phòng, tên thiết bị, nhãn báo thức, lời thoại người dùng/bot...) bắt buộc khai báo kiểu `Unicode` / `UnicodeText` trong SQLAlchemy để ánh xạ sang **`NVARCHAR`** trên SQL Server.
- **Thời gian & Múi giờ**:
  - Toàn bộ hệ thống thống nhất dùng múi giờ **`Asia/Ho_Chi_Minh`** thông qua `zoneinfo.ZoneInfo("Asia/Ho_Chi_Minh")` (kèm gói `tzdata` trên Windows).
  - Cột thời gian trên SQL Server dùng kiểu **`DATETIME2`** (`sqlalchemy.dialects.mssql.DATETIME2`), lưu/đọc nhất quán theo hàm tiện ích `now_vn()`.

---

## 4. Đồng Bộ / Bất Đồng Bộ, Socket.IO & Lifespan

1. **Mount Socket.IO dưới FastAPI (ASGI gốc là `backend.main:app`)**:
   - Tạo `sio = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins="*")`.
   - Tạo `app = FastAPI(..., lifespan=lifespan)`.
   - Mount Socket.IO vào FastAPI:
     ```python
     app.mount("/socket.io", socketio.ASGIApp(sio, socketio_path=""))
     ```
   - Giữ `backend.main:app` là ứng dụng ASGI gốc khi chạy Uvicorn để **`lifespan` của FastAPI luôn chắc chắn chạy 100%** (khởi tạo MQTT client, 3 background workers, AI warmup và đóng kết nối sạch khi tắt).
2. **Chạy duy nhất 1 Worker (`--workers 1`)**:
   - Luôn chạy Uvicorn với `--workers 1` vì trạng thái `esp32_online`, bộ đợi `threading.Event` chờ MQTT ACK, phiên Socket.IO và 3 background workers nằm trong bộ nhớ tiến trình.
3. **Endpoint truy vấn Database dùng `def` đồng bộ**:
   - Driver `pyodbc` hoạt động đồng bộ (blocking I/O).
   - Các route FastAPI có truy vấn SQL Server hoặc đợi `threading.Event` (MQTT ACK) phải khai báo bằng **`def` thường** (không dùng `async def`) để FastAPI tự động đẩy vào threadpool, không làm nghẽn `asyncio` event loop của Socket.IO.
4. **Cầu nối Thread `paho-mqtt` → Socket.IO Event Loop**:
   - Callback của `paho-mqtt` chạy trên luồng mạng riêng (`loop_start()`).
   - Khi cần phát sự kiện Socket.IO (`sio.emit(...)`) từ thread MQTT hoặc worker đồng bộ, **bắt buộc** đẩy coroutine về vòng lặp chính đã lưu trong `lifespan`:
     ```python
     asyncio.run_coroutine_threadsafe(sio.emit(event_name, payload), main_loop)
     ```

---

## 5. Phiên Bản Thư Viện Chuẩn & Lockfile

Sau khi cài đặt xong môi trường ảo `.venv`, bắt buộc xuất `pip freeze` ra các file lock tương ứng (`requirements-backend.lock.txt`, `requirements-ai.lock.txt`) để đảm bảo tái lập 100% khi đóng gói Docker và chấm khóa luận.

### 5.1. Backend (`requirements-backend.txt` — Python 3.11)
- `fastapi==0.115.*`
- `uvicorn[standard]==0.32.*`
- `SQLAlchemy==2.0.*`
- `alembic==1.14.*`
- `pyodbc==5.2.*`
- `pydantic==2.10.*`
- `pydantic-settings==2.6.*`
- `python-socketio==5.11.*` (Engine.IO v4)
- `paho-mqtt==2.1.*` (bắt buộc dùng `CallbackAPIVersion.VERSION2`)
- `PyJWT==2.9.*`
- `bcrypt==4.0.1` (gọi trực tiếp `bcrypt.hashpw` / `bcrypt.checkpw`, kiểm tra độ dài mật khẩu 8–64 ký tự và `<= 72` bytes UTF-8)
- `slowapi==0.1.9`
- `tzdata`
- `httpx==0.28.*`
- `pytest==8.3.*`

### 5.2. AI Inference & Training (`requirements-ai.txt` / `requirements-train.txt` — Python 3.11)
- `torch==2.4.*`
- `transformers==4.46.*`
- `peft==0.13.*`
- `sentencepiece==0.2.*`
- `pyvi==0.1.1` (chỉ dùng cho mô hình đối chứng baseline PhoBERT)
- `onnx==1.17.*`
- `onnxruntime==1.20.*`
- `faster-whisper==1.1.*`
- `ctranslate2==4.5.*`
- `scikit-learn==1.5.*`
- `seqeval==1.2.2`
- `jiwer==3.0.*`
- `sacrebleu==2.4.*`
- `rouge-score==0.1.2`
- `soundfile==0.12.*`
- `librosa==0.10.*`
- `matplotlib`
- `seaborn`

### 5.3. Android (`android/`)
- Gradle: `8.10.2`, Android Gradle Plugin (AGP): `8.7.3`
- SDK: `compileSdk = 35`, `minSdk = 26`, `targetSdk = 35`
- Kotlin: `2.1.0`, Compose Compiler Plugin: `org.jetbrains.kotlin.plugin.compose` `2.1.0`
- KSP: `com.google.devtools.ksp` `2.1.0-1.0.29` (dùng cho Room `2.6.1`, **tuyệt đối không dùng `kapt`**)
- Jetpack Compose BOM: `2024.09.00`
- Networking & Realtime: `io.socket:socket.io-client:2.1.0` (tương thích Engine.IO v4 của `python-socketio 5.11.*`), Retrofit `2.9.0`, OkHttp `4.12.0`
- DI & Biểu đồ: Koin `4.0.0`, MPAndroidChart `v3.1.0`

### 5.4. Firmware ESP32 (Arduino IDE 2.x)
- Hỗ trợ cả ESP32 Arduino Core `2.0.17` và `3.x` (trên Core `3.x` bắt buộc dùng `ledcAttachChannel(pin, freq, res, channel)` để tách kênh PWM quạt `2..5` khỏi Timer 0 của Servo).
- Thư viện:
  - `PubSubClient` `2.8`
  - `ArduinoJson` `7.2`
  - `DHT sensor library` `1.4.6`
  - `Adafruit Unified Sensor` `1.1.14`
  - `ESP32Servo` `3.0.5`

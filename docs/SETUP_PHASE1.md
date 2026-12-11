# Hướng Dẫn Thiết Lập Hạ Tầng Giai Đoạn 1 (SQL Server Express, Mosquitto & Firewall)

Tài liệu này hướng dẫn cấu hình chuẩn trên **Windows + PowerShell** cho:
1. **Microsoft SQL Server Express** (TCP/IP port `1433`, Mixed Mode Authentication, tạo database `SmartHomeDB`).
2. **Microsoft ODBC Driver 18 for SQL Server**.
3. **Mosquitto MQTT Broker trên Docker** (bắt buộc xác thực bằng `pwfile`).
4. **Windows Defender Firewall** cho 3 cổng TCP `1433`, `1883`, `8000`.

---

## 1. Cấu Hình Microsoft SQL Server Express (TCP/IP 1433 & Mixed Mode)

### Bước 1.1: Cài đặt SQL Server Express & ODBC Driver 18
- Cài đặt **SQL Server 2022 Express** (hoặc 2019 Express) và **SQL Server Management Studio (SSMS)** / `sqlcmd`.
- Cài đặt **Microsoft ODBC Driver 18 for SQL Server (x64)** (kiểm tra nhanh bằng `Test-Path C:\Windows\System32\msodbcsql18.dll` → `True`).

### Bước 1.2: Bật chế độ Mixed Mode Authentication & Tài khoản `sa` (hoặc User riêng)
1. Mở **SSMS**, đăng nhập bằng **Windows Authentication**.
2. Nhấp chuột phải vào tên Server gốc → **Properties** → mục **Security**:
   - Chọn **SQL Server and Windows Authentication mode** (Mixed Mode) → bấm **OK**.
3. Mở nhánh **Security → Logins**:
   - Đặt mật khẩu mạnh cho tài khoản `sa` (tab **Status** chọn **Login: Enabled**), hoặc tạo một Login mới riêng cho ứng dụng (ví dụ `smarthome_app`) và gán quyền `db_owner` trên database `SmartHomeDB`.

### Bước 1.3: Bật giao thức TCP/IP trên cổng tĩnh `1433`
1. Mở **SQL Server Configuration Manager**:
   - Vào **SQL Server Network Configuration → Protocols for SQLEXPRESS** (hoặc `MSSQLSERVER`).
   - Nhấp phải vào **TCP/IP** → chọn **Enable**.
2. Nhấp đúp vào **TCP/IP** → chuyển sang tab **IP Addresses**:
   - Kéo xuống cuối mục **IPAll**:
     - Xóa trống ô **TCP Dynamic Ports** (không để số `0`).
     - Nhập **`1433`** vào ô **TCP Port**.
   - Bấm **OK**.
3. Vào mục **SQL Server Services** → nhấp phải vào **SQL Server (SQLEXPRESS)** → chọn **Restart** để áp dụng Mixed Mode và cổng `1433`.

### Bước 1.4: Tạo Database `SmartHomeDB`
Chạy trong SSMS hoặc PowerShell (`sqlcmd`):
```powershell
sqlcmd -S 127.0.0.1,1433 -U sa -C -Q "IF DB_ID(N'SmartHomeDB') IS NULL CREATE DATABASE [SmartHomeDB];"
```
*(Tham số `-C` tin cậy chứng chỉ tự ký tương đương `TrustServerCertificate=yes`; hệ thống sẽ tự nhắc nhập mật khẩu mà không lưu mật khẩu rõ vào lịch sử lệnh).*

---

## 2. Tạo File Mật Khẩu `pwfile` & Khởi Chạy Mosquitto Docker

File `mosquitto/config/pwfile` chứa mật khẩu băm của MQTT Broker và đã được chặn trong `.gitignore`.

Đứng tại thư mục gốc `d:\Khoa_luan_tot_nghiep` trong **PowerShell**:

### Bước 2.1: Tạo `pwfile` bằng container `eclipse-mosquitto:2.0`
Chạy lệnh tương tác dưới đây (nhập mật khẩu MQTT khớp với biến `MQTT_PASSWORD` trong `.env` khi được hỏi — không truyền mật khẩu trực tiếp trên dòng lệnh để tránh lộ trong PowerShell history):

```powershell
docker run --rm -it -v "d:/Khoa_luan_tot_nghiep/mosquitto/config:/mosquitto/config" eclipse-mosquitto:2.0 mosquitto_passwd -c /mosquitto/config/pwfile smarthome_mqtt
```

### Bước 2.2: Khởi chạy dịch vụ Mosquitto
```powershell
docker compose up -d mosquitto
docker compose ps
```

---

## 3. Lệnh PowerShell Mở Windows Firewall Cho 3 Cổng TCP (`1433`, `1883`, `8000`)

Mở **Windows PowerShell với quyền Administrator** (`Run as Administrator`) và chạy 3 lệnh dưới đây:

1. **Cổng TCP `1433` (SQL Server)** — **CHỈ mở trong mạng `Private`** (và dải mạng nội bộ WSL2/Docker để container Backend ở Giai đoạn 7 gọi được `host.docker.internal:1433`, tuyệt đối không mở ra `Public`):
   ```powershell
   New-NetFirewallRule `
     -DisplayName "SmartHome - SQL Server TCP 1433 (Private & Docker Only)" `
     -Direction Inbound `
     -Action Allow `
     -Protocol TCP `
     -LocalPort 1433 `
     -Profile Private
   ```

2. **Cổng TCP `1883` (Mosquitto MQTT)** — cho phép mạch ESP32 thật kết nối vào laptop trong mạng LAN / Mobile Hotspot nội bộ:
   ```powershell
   New-NetFirewallRule `
     -DisplayName "SmartHome - Mosquitto MQTT TCP 1883 (Private LAN)" `
     -Direction Inbound `
     -Action Allow `
     -Protocol TCP `
     -LocalPort 1883 `
     -Profile Private
   ```

3. **Cổng TCP `8000` (FastAPI + Socket.IO)** — cho phép điện thoại Android kết nối vào Backend trong mạng LAN / Mobile Hotspot nội bộ:
   ```powershell
   New-NetFirewallRule `
     -DisplayName "SmartHome - FastAPI Backend TCP 8000 (Private LAN)" `
     -Direction Inbound `
     -Action Allow `
     -Protocol TCP `
     -LocalPort 8000 `
     -Profile Private
   ```

> **Mẹo Ngày Đi Bảo Vệ**: Khi phát Wi-Fi Hotspot trên Windows 10/11 hoặc nối vào Hotspot điện thoại, hãy vào **Settings → Network & internet → Wi-Fi → Properties** và chuyển **Network profile type** sang **Private network** để 3 rule Firewall trên có hiệu lực ngay, đồng thời Wi-Fi công cộng ở chế độ `Public` vẫn bị chặn an toàn.

---

## 4. Khởi Tạo `.venv` Python 3.11, Chạy Kiểm Tra & Xuất Lockfile

Đứng tại thư mục gốc `d:\Khoa_luan_tot_nghiep`:

```powershell
# 1. Tạo file .env từ .env.example và điền mật khẩu thật của SQL Server + Mosquitto
Copy-Item .env.example .env

# 2. Tạo môi trường ảo Python 3.11 chuẩn Windows (win_amd64 — không dùng MSYS2 python) và kích hoạt
& "C:\Users\OS\AppData\Local\Microsoft\WindowsApps\python3.11.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Cài đặt thư viện Backend & xuất lockfile chuẩn UTF-8 không BOM (tương thích Docker Linux)
python -m pip install --upgrade pip
python -m pip install -r requirements-backend.txt
python -c "import subprocess, pathlib; pathlib.Path('requirements-backend.lock.txt').write_text(subprocess.check_output(['python', '-m', 'pip', 'freeze'], text=True), encoding='utf-8')"

# 4. Cài đặt thư viện AI & xuất lockfile chuẩn UTF-8 không BOM
python -m pip install -r requirements-train.txt
python -c "import subprocess, pathlib; pathlib.Path('requirements-ai.lock.txt').write_text(subprocess.check_output(['python', '-m', 'pip', 'freeze'], text=True), encoding='utf-8')"

# 5. Kiểm chứng DoD Giai đoạn 1 (luôn chạy dạng python -m từ thư mục gốc)
python -m tests.check_connections
```

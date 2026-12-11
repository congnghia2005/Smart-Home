# Hợp Đồng Kỹ Thuật Hệ Thống (System Contract)

Tài liệu này quy định hợp đồng chuẩn xác 100% giữa **ESP32 Firmware**, **Mosquitto MQTT**, **FastAPI Backend + SQL Server**, **AI Pipeline**, và **Android App**. Mọi thành phần bắt buộc tuân thủ nguyên văn tên trường, kiểu dữ liệu, đơn vị, mã GPIO và luồng trạng thái dưới đây.

---

## 1. Danh Sách 4 Phòng Chuẩn

| `room_id` | Tên hiển thị (`name` - NVARCHAR) | Mã định danh (`slug` / slot `room`) |
| :---: | :--- | :--- |
| `1` | Phòng Khách | `living_room` |
| `2` | Phòng Ngủ | `bedroom` |
| `3` | Nhà Bếp | `kitchen` |
| `4` | Sân Vườn | `yard` |

---

## 2. Danh Sách 12 Thiết Bị & 2 Nút Nhấn Vật Lý

### 2.1. Bảng 12 Thiết Bị

| `id` | Tên thiết bị (`name`) | `room_id` | `type` | GPIO ESP32 | Phần cứng & Mạch điều khiển | Giá trị trạng thái / Lưu trữ |
| :---: | :--- | :---: | :--- | :---: | :--- | :--- |
| `1` | Đèn Phòng Khách | `1` | `"light"` | GPIO 18 | LED 5V + R 220Ω, Active-HIGH | `status`: `"on"` \| `"off"` |
| `2` | Đèn Phòng Ngủ | `2` | `"light"` | GPIO 19 | LED 5V + R 220Ω, Active-HIGH | `status`: `"on"` \| `"off"` |
| `3` | Đèn Bếp | `3` | `"light"` | GPIO 21 | LED 5V + R 220Ω, Active-HIGH | `status`: `"on"` \| `"off"` |
| `4` | Đèn Sân Vườn | `4` | `"light"` | GPIO 22 | LED 5V + R 220Ω, Active-HIGH (có Auto Light) | `status`: `"on"` \| `"off"` |
| `5` | Quạt Phòng Khách | `1` | `"fan"` | GPIO 26 | MOSFET 3.3V-logic AOD4184, LEDC ch 2 (có Auto Fan) | `status`: `"0"` \| `"1"` \| `"2"` \| `"3"` |
| `6` | Quạt Phòng Ngủ | `2` | `"fan"` | GPIO 25 | MOSFET 3.3V-logic AOD4184, LEDC ch 3 | `status`: `"0"` \| `"1"` \| `"2"` \| `"3"` |
| `7` | Quạt Bếp | `3` | `"fan"` | GPIO 33 | MOSFET 3.3V-logic AOD4184, LEDC ch 4 | `status`: `"0"` \| `"1"` \| `"2"` \| `"3"` |
| `8` | Quạt Thông Gió | `3` | `"fan"` | GPIO 32 | MOSFET 3.3V-logic AOD4184, LEDC ch 5 | `status`: `"0"` \| `"1"` \| `"2"` \| `"3"` |
| `9` | Cảm biến Nhiệt ẩm | `1` | `"sensor"` | GPIO 4 | DHT11 (lọc bỏ `isnan`, không publish nếu lỗi đọc) | Lưu `device_history`: `value1=temp` (`-10..60`), `value2=humi` (`0..100`), `unit1="°C"`, `unit2="%"` |
| `10` | Cảm biến Ánh sáng | `4` | `"light_sensor"` | GPIO 35 (ADC1) | Phân áp `3.3V -> LDR -> GPIO35 -> 10kΩ -> GND` (càng sáng `adc` càng cao `0..4095`) | Backend đổi `light_pct = round(adc / 4095 * 100, 1)`; lưu `device_history`: `value1=light_pct`, `value2=adc`, `unit1="%"`, `unit2="adc"` |
| `11` | Cửa Chính | `1` | `"door_lock"` | GPIO 13 | Servo MG90S, Timer 0 / LEDC ch 0 | `status`: `"locked"` \| `"unlocked"` |
| `12` | Loa Báo Thức | `2` | `"buzzer"` | GPIO 16 | Active Buzzer, Active-HIGH, failsafe trên ESP32 tự tắt sau tối đa **65 giây** | `status`: `"on"` \| `"off"` |

### 2.2. Bảng 2 Nút Nhấn Vật Lý Trên ESP32

| GPIO | Chế độ chân | Thiết bị tác động | Hành vi |
| :---: | :--- | :--- | :--- |
| GPIO 23 | `INPUT_PULLUP` (nối GND) | Đèn Phòng Khách (`id=1`) | Bấm nút đảo trạng thái `"on"` ↔ `"off"` ngay tại chỗ (kể cả khi mất mạng), nếu đang kết nối MQTT thì publish `home/state/device/1` với `"source": "button"`. |
| GPIO 27 | `INPUT_PULLUP` (nối GND) | Cửa Chính (`id=11`) | Bấm nút đảo trạng thái `"locked"` ↔ `"unlocked"` ngay tại chỗ (kể cả khi mất mạng), nếu đang kết nối MQTT thì publish `home/state/device/11` với `"source": "button"`. |

> **Lưu ý an toàn cho trường hợp mở rộng nút cứng vào thiết bị có Auto (`id=4` hoặc `id=5`)**: Bất kỳ thao tác điều khiển tay nào (`source="mqtt"` hoặc `source="button"`) tác động vào `id=4` hoặc `id=5` đều tự tắt chế độ Auto tương ứng và báo `home/state/auto/{type}` với `"source": "manual_override"`.

---

## 3. Hợp Đồng Giao Thức MQTT

- **Quy tắc kết nối bắt buộc của ESP32**: Kết nối MQTT với **`clean_session = true`** để tuyệt đối không nhận lại lệnh điều khiển/mở cửa cũ còn tồn đọng trong phiên trước sau khi rớt mạng kết nối lại.
- **Xác thực**: Mosquitto bật `allow_anonymous false`, yêu cầu `MQTT_USERNAME` và `MQTT_PASSWORD`.

### 3.1. Bảng Topics & Payload Chuẩn

#### 1) Trạng thái kết nối ESP32 & LWT: `home/system/esp32/status`
- **Chiều**: ESP32 / Broker (LWT) → Backend
- **QoS**: `1` | **Retain**: `True`
- **Payload khi ESP32 vừa kết nối thành công**:
  ```json
  {
    "online": true,
    "ip": "192.168.1.50"
  }
  ```
- **Payload Last Will & Testament (LWT khi mất điện/rớt mạng)**:
  ```json
  {
    "online": false
  }
  ```

#### 2) Lệnh điều khiển thiết bị: `home/control/device/{id}`
- **Chiều**: Backend → ESP32
- **QoS**: `1` | **Retain**: `False`
- **Quy tắc chắn Offline**: Nếu `esp32_online == False`, Backend trả ngay **HTTP 503 (`ESP32_OFFLINE`)**, **tuyệt đối không publish** lệnh lên MQTT.
- **Payload cho Đèn (`id` 1..4) và Loa Báo Thức (`id` 12)**:
  ```json
  {
    "req_id": "550e8400-e29b-41d4-a716-446655440000",
    "state": "ON"
  }
  ```
  (`"state"` nhận `"ON"` hoặc `"OFF"`)
- **Payload cho Quạt (`id` 5..8)**:
  ```json
  {
    "req_id": "550e8400-e29b-41d4-a716-446655440001",
    "speed": 2
  }
  ```
  (`"speed"` nhận số nguyên `0`, `1`, `2`, `3`)
- **Payload cho Cửa Chính (`id` 11)**:
  ```json
  {
    "req_id": "550e8400-e29b-41d4-a716-446655440002",
    "action": "LOCK"
  }
  ```
  (`"action"` nhận `"LOCK"` hoặc `"UNLOCK"`)

#### 3) Phản hồi trạng thái & ACK thiết bị: `home/state/device/{id}`
- **Chiều**: ESP32 → Backend
- **QoS**: `1` | **Retain**: `True`
- **Nguồn phát (`source`)**: `"mqtt"` | `"button"` | `"auto"` | `"failsafe"` | `"boot"`
- **Payload mẫu cho Đèn / Loa (`id` 1..4, 12)**:
  ```json
  {
    "req_id": "550e8400-e29b-41d4-a716-446655440000",
    "device_id": 1,
    "state": "on",
    "speed": null,
    "source": "mqtt"
  }
  ```
- **Payload mẫu cho Quạt (`id` 5..8)**:
  ```json
  {
    "req_id": "550e8400-e29b-41d4-a716-446655440001",
    "device_id": 5,
    "state": "2",
    "speed": 2,
    "source": "mqtt"
  }
  ```
- **Payload mẫu cho Cửa Chính (`id` 11, ví dụ bấm nút cứng `req_id` là `null`)**:
  ```json
  {
    "req_id": null,
    "device_id": 11,
    "state": "locked",
    "speed": null,
    "source": "button"
  }
  ```

#### 4) Lệnh bật/tắt Chế độ Tự động: `home/control/auto/{type}`
- **Chiều**: Backend → ESP32 (`{type}` thuộc `light` | `fan` | `all`)
- **QoS**: `1` | **Retain**: `False`
- **Payload**:
  ```json
  {
    "req_id": "550e8400-e29b-41d4-a716-446655440003",
    "enabled": true
  }
  ```

#### 5) Trạng thái Chế độ Tự động (ACK): `home/state/auto/{type}`
- **Chiều**: ESP32 → Backend (`{type}` thuộc `light` | `fan`; khi nhận lệnh `all`, ESP32 phản hồi cả 2 topic `home/state/auto/light` và `home/state/auto/fan`)
- **QoS**: `1` | **Retain**: `True`
- **Nguồn phát (`source`)**: `"mqtt"` | `"manual_override"` | `"boot"`
- **Payload**:
  ```json
  {
    "req_id": "550e8400-e29b-41d4-a716-446655440003",
    "type": "light",
    "enabled": true,
    "source": "mqtt"
  }
  ```

#### 6) Dữ liệu Cảm biến định kỳ (mỗi 5 giây): `home/sensors/9` & `home/sensors/10`
- **Chiều**: ESP32 → Backend
- **QoS**: `0` | **Retain**: `False` | **Chu kỳ**: `5 giây`
- **Payload `home/sensors/9` (DHT11 — chỉ gửi khi đọc hợp lệ, bỏ qua nếu `isnan`)**:
  ```json
  {
    "temp": 28.5,
    "humi": 65.0
  }
  ```
- **Payload `home/sensors/10` (LDR GPIO 35)**:
  ```json
  {
    "adc": 2500
  }
  ```

---

## 4. Luật Chế Độ Tự Động (Auto Mode Trên ESP32)

1. **`auto/light` (quản lý Đèn Sân Vườn `id=4`)**:
   - **Bật đèn (`"on"`)**: khi `adc < 1024` (`< 25%`) liên tiếp trong **2 chu kỳ đọc cảm biến (10 giây)**.
   - **Tắt đèn (`"off"`)**: khi `adc > 1433` (`> 35%`) liên tiếp trong **2 chu kỳ đọc cảm biến (10 giây)**.
   - Vùng trễ (hysteresis) `1024..1433`: giữ nguyên trạng thái hiện tại để chống nhấp nháy.
   - **Cooldown**: tối thiểu **30 giây** giữa hai lần chuyển trạng thái tự động liên tiếp.
2. **`auto/fan` (quản lý Quạt Phòng Khách `id=5`)**:
   - **Bật quạt `speed=2`**: khi `temp >= 31.0°C`.
   - **Tắt quạt `speed=0`**: khi `temp <= 28.5°C`.
   - Vùng trễ `28.5°C < temp < 31.0°C`: giữ nguyên trạng thái hiện tại.
   - **Cooldown**: tối thiểu **30 giây** giữa hai lần chuyển trạng thái tự động liên tiếp.
3. **Luật Manual Override**:
   - Bất kỳ lệnh điều khiển tay nào (`source="mqtt"` hoặc `source="button"`) tác động trực tiếp vào `id=4` (Đèn Sân Vườn) sẽ tự động tắt `auto/light` (`enabled=false`) và publish ngay `home/state/auto/light` với `"source": "manual_override"`.
   - Bất kỳ lệnh điều khiển tay nào (`source="mqtt"` hoặc `source="button"`) tác động trực tiếp vào `id=5` (Quạt Phòng Khách) sẽ tự động tắt `auto/fan` (`enabled=false`) và publish ngay `home/state/auto/fan` với `"source": "manual_override"`.

---

## 5. Hợp Đồng 6 Sự Kiện Socket.IO (Server → Android)

- Endpoint mount: `/socket.io` (Engine.IO v4).
- Xác thực kết nối: Android truyền JWT qua `auth={"token": "<jwt>"}` (hoặc header `Authorization: Bearer <jwt>`).

### 1) `device_update`
```json
{
  "device_id": 1,
  "room_id": 1,
  "type": "light",
  "name": "Đèn Phòng Khách",
  "state": "on",
  "speed": null,
  "source": "mqtt",
  "updated_at": "2026-12-08T08:00:00+07:00"
}
```

### 2) `sensor_update`
```json
{
  "device_id": 9,
  "type": "sensor",
  "value1": 28.5,
  "value2": 65.0,
  "unit1": "°C",
  "unit2": "%",
  "timestamp": "2026-12-08T08:00:00+07:00"
}
```
*(Với `device_id: 10`, `"type": "light_sensor"`, `"value1": 61.1`, `"value2": 2500`, `"unit1": "%"`, `"unit2": "adc"`)*

### 3) `auto_update`
```json
{
  "type": "light",
  "enabled": false,
  "source": "manual_override"
}
```

### 4) `schedule_updated`
```json
{
  "action": "created",
  "schedule_id": 12,
  "device_id": 1,
  "command": "OFF",
  "trigger_time": "2026-12-08T22:00:00+07:00"
}
```
*(`"action"` nhận `"created"` | `"cancelled"` | `"executed"`)*

### 5) `alarm_triggered`
```json
{
  "alarm_id": "alarm_a1b2c3",
  "label": "Dậy đi học",
  "time": "06:30"
}
```

### 6) `esp32_status`
```json
{
  "online": true,
  "timestamp": "2026-12-08T08:00:00+07:00"
}
```

---

## 6. Hợp Đồng REST API & Cơ Chế Chờ ACK

### 6.1. Wrapper JSON Chuẩn Cho Toàn Bộ 11 Nhóm Routers

Mọi response từ REST API (cả thành công lẫn lỗi) đều trả về đúng cấu trúc phong bì:

```json
{
  "status": "success",
  "error_code": null,
  "message": "Thao tác thành công",
  "data": {}
}
```

Khi xảy ra lỗi (`HTTP 4xx / 5xx`):
```json
{
  "status": "error",
  "error_code": "ESP32_ACK_TIMEOUT",
  "message": "Không nhận được phản hồi ACK từ ESP32 sau 3.0 giây",
  "data": null
}
```

**Các mã `error_code` chuẩn**:
- `VALIDATION_ERROR` (400 / 422)
- `AUDIO_TOO_LARGE` (413 — vượt `MAX_AUDIO_MB=5`)
- `AUDIO_TOO_LONG` (400 — vượt `MAX_AUDIO_SECONDS=10.5`)
- `UNAUTHORIZED` (401 — sai thông tin đăng nhập hoặc JWT hết hạn/không hợp lệ)
- `INVALID_INVITE_CODE` (403 — sai `REGISTER_INVITE_CODE`)
- `FORBIDDEN` (403)
- `NOT_FOUND` (404)
- `CONFLICT` (409 — trùng username)
- `RATE_LIMITED` (429 — vượt ngưỡng slowapi)
- `ESP32_OFFLINE` (503 — `esp32_online == False`)
- `ESP32_ACK_TIMEOUT` (504 — quá `ACK_TIMEOUT_SEC = 3.0s` không nhận được ACK)
- `INTERNAL_ERROR` (500)

### 6.2. Cơ Chế Chờ ACK Trên Các API Điều Khiển (`/api/control/*`, `/api/bulk/*`)

1. Kiểm tra `esp32_online`: nếu `False` → trả ngay **HTTP 503** (`error_code = "ESP32_OFFLINE"`), tuyệt đối không publish MQTT.
2. Nếu `esp32_online == True`:
   - Sinh `req_id = str(uuid.uuid4())`.
   - Đăng ký `threading.Event` vào bảng đợi ACK theo `req_id` (hỗ trợ khớp fallback theo `device_id` / `auto_type`).
   - Publish lệnh lên `home/control/device/{id}` hoặc `home/control/auto/{type}` (QoS 1, `retain=False`).
   - Chờ `event.wait(timeout=ACK_TIMEOUT_SEC)` với `ACK_TIMEOUT_SEC = 3.0` giây:
     - **Nhận kịp ACK trong 3.0s**: cập nhật trạng thái thực tế vào SQL Server, phát `device_update` / `auto_update` qua Socket.IO, trả **HTTP 200 OK** kèm trạng thái mới trong `data`.
     - **Quá 3.0s không nhận được ACK**: dọn waiter, không ghi trạng thái giả vào DB, trả **HTTP 504 Gateway Timeout** (`error_code = "ESP32_ACK_TIMEOUT"`).

### 6.3. Danh Sách 11 Nhóm Routers & Schema Trọng Tâm

1. **Health (`/api/health`)**:
   - `GET /api/health` → trả trạng thái server, kết nối SQL Server, MQTT, `esp32_online`.
2. **Auth (`/api/auth`)**:
   - `POST /api/auth/register` (body: `username`, `password` 8–64 ký tự & `<= 72` bytes UTF-8, `invite_code`; có rate-limit)
   - `POST /api/auth/login` (body: `username`, `password`; có rate-limit; trả `access_token`, `token_type="bearer"`, `user`)
   - `GET /api/auth/me`
3. **Status (`/api/status`)**:
   - `GET /api/status/rooms` → danh sách 4 phòng.
   - `GET /api/status/devices` → trả về đầy đủ mảng 12 thiết bị, trạng thái Auto và trạng thái ESP32:
     ```json
     {
       "status": "success",
       "error_code": null,
       "message": "OK",
       "data": {
         "devices": [
           {
             "id": 1,
             "name": "Đèn Phòng Khách",
             "room_id": 1,
             "room_name": "Phòng Khách",
             "type": "light",
             "gpio_pin": 18,
             "status": "on",
             "speed": null,
             "updated_at": "2026-12-08T08:00:00+07:00"
           }
         ],
         "auto_modes": {
           "light": true,
           "fan": false
         },
         "esp32_online": true
       }
     }
     ```
4. **Control đơn lẻ (`/api/control`)**:
   - `POST /api/control/device/{device_id}` (body tuỳ loại thiết bị: `{"state": "ON"|"OFF"}` cho đèn/loa, `{"speed": 0..3}` cho quạt, `{"action": "LOCK"|"UNLOCK"}` cho cửa; chờ ACK tối đa 3.0s).
   - `POST /api/control/auto/{auto_type}` (`auto_type` thuộc `light` | `fan` | `all`, body: `{"enabled": true|false}`; chờ ACK tối đa 3.0s).
5. **Bulk Control (`/api/bulk`)**:
   - `POST /api/bulk/control` (điều khiển hàng loạt theo danh sách lệnh, theo phòng hoặc toàn nhà, ví dụ tắt toàn bộ đèn / tắt toàn bộ quạt; chờ ACK cho các lệnh gửi đi).
6. **Sensors (`/api/sensors`)**:
   - `GET /api/sensors/latest` → giá trị mới nhất của cảm biến `id=9` (nhiệt độ, độ ẩm) và `id=10` (`light_pct`, `adc`).
   - `GET /api/sensors/history/{device_id}?limit=100` → lịch sử từ bảng `device_history` cho biểu đồ MPAndroidChart.
7. **Schedules (`/api/schedules`)**:
   - `GET /api/schedules`
   - `POST /api/schedules` (hẹn giờ bật/tắt/tốc độ/khóa cho `device_id` tại `trigger_time` DATETIME2 `Asia/Ho_Chi_Minh`)
   - `DELETE /api/schedules/{schedule_id}`
8. **Alarms (`/api/alarms`)**:
   - `GET /api/alarms`
   - `POST /api/alarms` — schema chuẩn:
     - `time`: chuỗi `"HH:MM"` (24h, theo `Asia/Ho_Chi_Minh`)
     - `label`: chuỗi NVARCHAR (ví dụ `"Dậy đi học"`)
     - `repeat_mode`: thuộc `"once"` | `"daily"` | `"weekdays"`
     - `enabled`: `bool`
   - `PATCH /api/alarms/{alarm_id}` (bật/tắt hoặc sửa báo thức)
   - `DELETE /api/alarms/{alarm_id}`
   - **Hành vi kích hoạt báo thức (`buzzer_alarm_worker`)**: Khi tới giờ và chưa kích hoạt trong ngày (`last_triggered_date != today_vn`), chỉ bật **`id=12` (Loa Báo Thức)** + **`id=2` (Đèn Phòng Ngủ)**, phát sự kiện `alarm_triggered`, và tự động gửi lệnh tắt sau **60 giây** (ngoài ra ESP32 có lớp bảo vệ cứng tự ngắt `id=12` ở **65 giây**).
9. **Voice & Chat AI (`/api/voice`)**:
   - `POST /api/voice/message` (body: `{"text": "..."}`)
   - `POST /api/voice/upload` (`multipart/form-data` trường `file` WAV `<= 5 MB`, thời lượng `<= 10.5 giây`)
   - `GET /api/voice/conversations?limit=100`
   - **Schema `data` chuẩn trả về của `/api/voice/message` và `/api/voice/upload`**:
     ```json
     {
       "reply": "Đã bật Đèn Phòng Khách giúp bạn.",
       "reply_tts": "Đã bật đèn phòng khách giúp bạn.",
       "transcript": "bật đèn phòng khách",
       "intent": "turn_on_light",
       "slots": {
         "device": "đèn",
         "room": "phòng khách"
       },
       "requires_confirmation": false
     }
     ```
10. **Context Suggestions (`/api/context`)**:
    - `GET /api/context/suggestions` → danh sách gợi ý ngữ cảnh đang còn hiệu lực (`expires_at > now_vn()`) của người dùng.
    - `POST /api/context/suggestions/{suggestion_id}/accept` → chấp nhận thực thi gợi ý.
    - `POST /api/context/suggestions/{suggestion_id}/dismiss` → bỏ qua gợi ý.
11. **Weather (`/api/weather`)**:
    - `GET /api/weather/current` → lấy thông tin thời tiết bên ngoài kết hợp nhiệt ẩm trong nhà; bắt buộc bắt mọi lỗi mất Internet / DNS / timeout để trả về dữ liệu dự phòng an toàn (`is_offline_fallback: true`) với HTTP 200 thay vì crash 500 khi bảo vệ ở phòng không có Internet.

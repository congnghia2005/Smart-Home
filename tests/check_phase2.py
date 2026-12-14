"""Kiểm chứng tự động toàn bộ DoD Giai đoạn 2 trên SQL Server + Mosquitto + Uvicorn + Simulator.

Cách chạy từ thư mục gốc dự án:
    python -m tests.check_phase2
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import List

import httpx
from sqlalchemy import text
from websockets.sync.client import connect as ws_connect

from backend.core.config import get_settings
from backend.core.database import engine, init_db

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_8_TABLES = {
    "alarms",
    "conversations",
    "device_history",
    "devices",
    "pending_suggestions",
    "rooms",
    "schedules",
    "users",
}


def assert_step(condition: bool, label: str, detail: str = "") -> None:
    if not condition:
        msg = f"[FAIL] {label}" + (f" -> {detail}" if detail else "")
        print(msg, flush=True)
        raise AssertionError(msg)
    print(f"[PASS] {label}", flush=True)


def verify_sql_server_schema() -> None:
    init_db()
    with engine.connect() as conn:
        rows = {
            str(r[0])
            for r in conn.execute(
                text(
                    "SELECT TABLE_NAME FROM INFORMATION_SCHEMA.TABLES "
                    "WHERE TABLE_TYPE = 'BASE TABLE'"
                )
            ).all()
        }
        missing = EXPECTED_8_TABLES - rows
        assert_step(
            not missing,
            f"SQL Server có đủ 8 bảng nghiệp vụ ({sorted(EXPECTED_8_TABLES)})",
            f"Thiếu: {missing}",
        )

        # Kiểm tra kiểu NVARCHAR & DATETIME2
        room_name_type = conn.execute(
            text(
                "SELECT DATA_TYPE FROM INFORMATION_SCHEMA.COLUMNS "
                "WHERE TABLE_NAME='rooms' AND COLUMN_NAME='name'"
            )
        ).scalar_one()
        dev_updated_type = conn.execute(
            text(
                "SELECT DATA_TYPE FROM INFORMATION_SCHEMA.COLUMNS "
                "WHERE TABLE_NAME='devices' AND COLUMN_NAME='updated_at'"
            )
        ).scalar_one()
        assert_step(
            str(room_name_type).lower() == "nvarchar" and str(dev_updated_type).lower() == "datetime2",
            "Kiểu dữ liệu chuẩn SQL Server (NVARCHAR cho Tiếng Việt, DATETIME2 cho thời gian)",
            f"rooms.name={room_name_type}, devices.updated_at={dev_updated_type}",
        )

        room_count = conn.execute(text("SELECT COUNT(*) FROM rooms")).scalar_one()
        dev_count = conn.execute(text("SELECT COUNT(*) FROM devices")).scalar_one()
        assert_step(
            room_count == 4 and dev_count == 12,
            "Seed chuẩn 4 Phòng và 12 Thiết bị trong SQL Server",
            f"rooms={room_count}, devices={dev_count}",
        )


def clear_retained_esp32_online_if_needed() -> None:
    """Đảm bảo trạng thái esp32_online khởi đầu là False trước khi bật Simulator."""
    import json
    import paho.mqtt.client as mqtt
    from paho.mqtt.enums import CallbackAPIVersion

    cfg = get_settings()
    cli = mqtt.Client(CallbackAPIVersion.VERSION2, clean_session=True)
    cli.username_pw_set(cfg.MQTT_USERNAME, cfg.MQTT_PASSWORD.get_secret_value())
    try:
        cli.connect(cfg.MQTT_BROKER, cfg.MQTT_PORT, keepalive=10)
    except OSError as exc:
        raise AssertionError(
            f"[FAIL] Không kết nối được Mosquitto ({cfg.MQTT_BROKER}:{cfg.MQTT_PORT}): {exc}. "
            "Vui lòng mở Docker Desktop và chạy 'docker compose up -d mosquitto'."
        ) from exc
    cli.loop_start()
    info = cli.publish("home/system/esp32/status", json.dumps({"online": False}), qos=1, retain=True)
    info.wait_for_publish(timeout=2.0)
    cli.loop_stop()
    cli.disconnect()


def main() -> int:
    print("=" * 74, flush=True)
    print("KIỂM CHỨNG TOÀN DIỆN DOD GIAI ĐOẠN 2 (BACKEND + SQL SERVER + SIMULATOR)", flush=True)
    print("=" * 74, flush=True)

    cfg = get_settings()
    verify_sql_server_schema()
    clear_retained_esp32_online_if_needed()

    test_port = 18000
    base_url = f"http://127.0.0.1:{test_port}"
    uvicorn_logs: List[str] = []
    ready_event = threading.Event()

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    uvicorn_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(test_port),
            "--workers",
            "1",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )

    def _read_uvicorn_output() -> None:
        assert uvicorn_proc.stdout is not None
        for line in uvicorn_proc.stdout:
            stripped = line.rstrip()
            uvicorn_logs.append(stripped)
            if "Application startup complete" in stripped:
                ready_event.set()

    reader_thread = threading.Thread(target=_read_uvicorn_output, daemon=True)
    reader_thread.start()

    sim_proc: subprocess.Popen | None = None
    ws_sock = None
    ws_stop = threading.Event()
    received_socket_events: List[str] = []

    def _ws_listener_loop(sock) -> None:
        while not ws_stop.is_set():
            try:
                msg = sock.recv(timeout=0.5)
            except TimeoutError:
                continue
            except Exception:
                break
            if isinstance(msg, str):
                if msg == "2":  # Engine.IO ping -> pong
                    try:
                        sock.send("3")
                    except Exception:
                        break
                elif msg.startswith("42"):  # Socket.IO EVENT packet: 42["event_name", {...}]
                    try:
                        arr = json.loads(msg[2:])
                        if isinstance(arr, list) and arr:
                            received_socket_events.append(str(arr[0]))
                    except json.JSONDecodeError:
                        continue

    try:
        started = ready_event.wait(timeout=15.0)
        joined_logs = "\n".join(uvicorn_logs)
        assert_step(started, "Khởi động Uvicorn (backend.main:app --workers 1)", joined_logs)
        assert_step(
            "[LIFESPAN] MQTT connected" in joined_logs,
            "Console log có '[LIFESPAN] MQTT connected'",
        )
        assert_step(
            "[LIFESPAN] 3 workers started" in joined_logs,
            "Console log có '[LIFESPAN] 3 workers started'",
        )
        assert_step(
            "[LIFESPAN] AI warmup completed" in joined_logs,
            "Console log có '[LIFESPAN] AI warmup completed'",
        )

        with httpx.Client(base_url=base_url, timeout=8.0) as client:
            # 1. Health
            r_health = client.get("/api/health")
            assert_step(r_health.status_code == 200, "GET /api/health trả 200 OK")

            # 2. Auth Security (401 sai pass, 403 sai invite_code, 400 >72 bytes bcrypt, 200 login)
            r_bad_login = client.post(
                "/api/auth/login",
                json={"username": cfg.ADMIN_USERNAME, "password": "WrongPassword999"},
            )
            assert_step(
                r_bad_login.status_code == 401 and r_bad_login.json()["error_code"] == "UNAUTHORIZED",
                "Đăng nhập sai mật khẩu trả 401 UNAUTHORIZED",
            )

            r_bad_invite = client.post(
                "/api/auth/register",
                json={
                    "username": "intruder_test",
                    "password": "ValidPassword123",
                    "invite_code": "WRONG_CODE",
                },
            )
            assert_step(
                r_bad_invite.status_code == 403
                and r_bad_invite.json()["error_code"] == "INVALID_INVITE_CODE",
                "Đăng ký sai REGISTER_INVITE_CODE trả 403 INVALID_INVITE_CODE",
            )

            # 30 ký tự tiếng Việt có dấu > 72 bytes UTF-8 nhưng < 64 ký tự
            over_72_utf8_pw = "Ẩ" * 30  # 30 * 3 = 90 bytes UTF-8
            r_over72 = client.post(
                "/api/auth/register",
                json={
                    "username": "utf8_test_user",
                    "password": over_72_utf8_pw,
                    "invite_code": cfg.REGISTER_INVITE_CODE.get_secret_value(),
                },
            )
            assert_step(
                r_over72.status_code == 400,
                "Chặn mật khẩu vượt quá 72 bytes UTF-8 của bcrypt (400 VALIDATION_ERROR)",
            )

            r_login = client.post(
                "/api/auth/login",
                json={
                    "username": cfg.ADMIN_USERNAME,
                    "password": cfg.ADMIN_PASSWORD.get_secret_value(),
                },
            )
            assert_step(r_login.status_code == 200, "Đăng nhập Admin trả 200 OK + JWT")
            token = r_login.json()["data"]["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            # 3. Socket.IO JWT Protection (Engine.IO v4 wire protocol: EIO=4&transport=websocket)
            ws_url = f"ws://127.0.0.1:{test_port}/socket.io/?EIO=4&transport=websocket"
            with ws_connect(ws_url, open_timeout=5) as unauth_ws:
                eio_open = unauth_ws.recv(timeout=3)
                assert_step(
                    isinstance(eio_open, str) and eio_open.startswith("0{"),
                    "Socket.IO Engine.IO v4 mở kết nối WebSocket tại /socket.io",
                )
                unauth_ws.send("40{}")
                sio_resp = str(unauth_ws.recv(timeout=3))
                assert_step(
                    sio_resp.startswith("44") and "UNAUTHORIZED" in sio_resp,
                    "Socket.IO từ chối kết nối không có JWT (gói 44 UNAUTHORIZED)",
                    sio_resp,
                )

            with ws_connect(ws_url, open_timeout=5) as auth_ws:
                _ = auth_ws.recv(timeout=3)  # Engine.IO 0{...}
                auth_ws.send("40" + json.dumps({"token": token}))
                auth_ack = str(auth_ws.recv(timeout=3))
                assert_step(
                    auth_ack.startswith("40{"),
                    "Socket.IO kết nối thành công khi có JWT hợp lệ (gói 40 sid)",
                    auth_ack,
                )
                ws_thread = threading.Thread(target=_ws_listener_loop, args=(auth_ws,), daemon=True)
                ws_thread.start()

                # 4. Khi chưa chạy Simulator -> Điều khiển trả ngay 503 ESP32_OFFLINE
                r_offline = client.post(
                    "/api/control/device/1",
                    headers=headers,
                    json={"state": "ON"},
                )
                assert_step(
                    r_offline.status_code == 503
                    and r_offline.json()["error_code"] == "ESP32_OFFLINE",
                    "Khi Simulator tắt: POST /api/control/device/1 trả ngay 503 ESP32_OFFLINE",
                )

                # 5. Khởi chạy Simulator ESP32 -> Điều khiển nhận ACK trả 200 OK
                sim_proc = subprocess.Popen(
                    [sys.executable, "-m", "simulator.esp32_sim", "--headless"],
                    cwd=str(PROJECT_ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )

                # Đợi Simulator báo online=true lên Backend (tối đa 4s)
                sim_online = False
                for _ in range(20):
                    st = client.get("/api/status/devices", headers=headers).json()["data"]
                    if st["esp32_online"]:
                        sim_online = True
                        break
                    time.sleep(0.2)
                assert_step(sim_online, "Simulator ESP32 kết nối & đồng bộ esp32_online=True")

                r_ctrl_on = client.post(
                    "/api/control/device/1",
                    headers=headers,
                    json={"state": "ON"},
                )
                assert_step(
                    r_ctrl_on.status_code == 200
                    and r_ctrl_on.json()["data"]["device"]["state"] == "on",
                    "Khi Simulator chạy: POST /api/control/device/1 nhận ACK trả 200 OK (state='on')",
                )

                # Bật Auto Light rồi bấm tay Đèn Sân Vườn (id=4) -> kiểm chứng Manual Override
                r_auto = client.post(
                    "/api/control/auto/light",
                    headers=headers,
                    json={"enabled": True},
                )
                assert_step(
                    r_auto.status_code == 200
                    and r_auto.json()["data"]["auto_modes"]["light"] is True,
                    "POST /api/control/auto/light bật Auto Light trả 200 OK",
                )

                r_override = client.post(
                    "/api/control/device/4",
                    headers=headers,
                    json={"state": "ON"},
                )
                time.sleep(0.25)
                st_after = client.get("/api/status/devices", headers=headers).json()["data"]
                assert_step(
                    r_override.status_code == 200 and st_after["auto_modes"]["light"] is False,
                    "Manual Override: điều khiển tay Đèn Sân Vườn (id=4) tự động tắt Auto Light",
                )

                # Kiểm tra Weather API
                r_weather = client.get("/api/weather/current", headers=headers)
                assert_step(
                    r_weather.status_code == 200
                    and "is_offline_fallback" in r_weather.json()["data"],
                    "GET /api/weather/current trả 200 OK kèm cờ is_offline_fallback",
                )

                # Kiểm tra luật PIN mở Cửa Chính qua /api/voice/message
                r_voice1 = client.post(
                    "/api/voice/message",
                    headers=headers,
                    json={"text": "Mở khóa cửa chính"},
                )
                assert_step(
                    r_voice1.status_code == 200
                    and r_voice1.json()["data"]["requires_confirmation"] is True,
                    "Voice mở cửa chính lượt 1 bắt buộc hỏi xác nhận mã PIN",
                )

                time.sleep(0.3)
                assert_step(
                    "device_update" in received_socket_events and "auto_update" in received_socket_events,
                    f"Socket.IO nhận realtime sự kiện từ Backend ({sorted(set(received_socket_events))})",
                )

                # 6. Tắt Simulator -> kiểm chứng Backend trả lại 503 ESP32_OFFLINE
                sim_proc.terminate()
                sim_proc.wait(timeout=5.0)
                sim_proc = None

                # Đẩy trạng thái offline (trong trường hợp terminate trên Windows cắt ngang trước khi gửi gói cuối)
                clear_retained_esp32_online_if_needed()
                for _ in range(15):
                    if not client.get("/api/status/devices", headers=headers).json()["data"]["esp32_online"]:
                        break
                    time.sleep(0.15)

                r_offline_after = client.post(
                    "/api/control/device/1",
                    headers=headers,
                    json={"state": "OFF"},
                )
                assert_step(
                    r_offline_after.status_code == 503
                    and r_offline_after.json()["error_code"] == "ESP32_OFFLINE",
                    "Sau khi tắt Simulator: POST /api/control/device/1 trả đúng 503 ESP32_OFFLINE",
                )

                ws_stop.set()

        print("=" * 74, flush=True)
        print("KẾT QUẢ CHUNG GIAI ĐOẠN 2: PASS 100% TOÀN BỘ TIÊU CHÍ DOD!", flush=True)
        print("=" * 74, flush=True)
        return 0
    finally:
        ws_stop.set()
        if ws_sock is not None:
            try:
                ws_sock.close()
            except OSError:
                print("[INFO] Socket.IO test client closed.", flush=True)
        if sim_proc is not None and sim_proc.poll() is None:
            sim_proc.kill()
        if uvicorn_proc.poll() is None:
            uvicorn_proc.terminate()
            try:
                uvicorn_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                uvicorn_proc.kill()


if __name__ == "__main__":
    sys.exit(main())

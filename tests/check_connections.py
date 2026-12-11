"""Kiểm tra kết nối Microsoft SQL Server (ODBC Driver 18) và Mosquitto MQTT (API v2).

Cách chạy duy nhất (đứng tại thư mục gốc dự án):
    python -m tests.check_connections
"""

from __future__ import annotations

import json
import os
import sys
import threading
import uuid
from pathlib import Path
from typing import Dict

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

REQUIRED_ENV_KEYS = (
    "SQL_SERVER_HOST",
    "SQL_SERVER_PORT",
    "SQL_SERVER_DB",
    "SQL_SERVER_USER",
    "SQL_SERVER_PASSWORD",
    "MQTT_BROKER",
    "MQTT_PORT",
    "MQTT_USERNAME",
    "MQTT_PASSWORD",
)


def load_dotenv_file(env_path: Path) -> Dict[str, str]:
    """Đọc file .env thủ công an toàn, không ghi log giá trị bí mật."""
    if not env_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file cấu hình '{env_path.name}' tại thư mục gốc. "
            "Hãy copy '.env.example' sang '.env' và điền thông tin thật."
        )

    loaded: Dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        loaded[key] = value
        if key not in os.environ:
            os.environ[key] = value
    return loaded


def get_validated_config() -> Dict[str, str]:
    """Kiểm tra sự tồn tại của các biến môi trường bắt buộc (không in giá trị secret)."""
    load_dotenv_file(ENV_PATH)
    config: Dict[str, str] = {}
    missing_or_placeholder = []

    for key in REQUIRED_ENV_KEYS:
        val = os.environ.get(key, "").strip()
        if not val or val.startswith("CHANGE_ME"):
            missing_or_placeholder.append(key)
        config[key] = val

    if missing_or_placeholder:
        joined = ", ".join(missing_or_placeholder)
        raise ValueError(
            f"Các biến môi trường sau trong .env chưa được cấu hình hoặc vẫn để giá trị mẫu: {joined}"
        )

    config["SQL_ODBC_DRIVER"] = os.environ.get(
        "SQL_ODBC_DRIVER", "ODBC Driver 18 for SQL Server"
    ).strip()
    config["SQL_ENCRYPT"] = os.environ.get("SQL_ENCRYPT", "yes").strip()
    config["SQL_TRUST_SERVER_CERTIFICATE"] = os.environ.get(
        "SQL_TRUST_SERVER_CERTIFICATE", "yes"
    ).strip()
    return config


def check_sql_server(cfg: Dict[str, str]) -> bool:
    """Kiểm tra kết nối tới Microsoft SQL Server và in kết quả SELECT @@VERSION."""
    host = cfg["SQL_SERVER_HOST"]
    port = int(cfg["SQL_SERVER_PORT"])
    database = cfg["SQL_SERVER_DB"]
    username = cfg["SQL_SERVER_USER"]
    driver = cfg["SQL_ODBC_DRIVER"]

    connection_url = URL.create(
        drivername="mssql+pyodbc",
        username=username,
        password=cfg["SQL_SERVER_PASSWORD"],
        host=host,
        port=port,
        database=database,
        query={
            "driver": driver,
            "Encrypt": cfg["SQL_ENCRYPT"],
            "TrustServerCertificate": cfg["SQL_TRUST_SERVER_CERTIFICATE"],
        },
    )

    safe_url_str = connection_url.render_as_string(hide_password=True)
    print(f"[SQL SERVER] Đang kết nối tới: {safe_url_str}")

    engine = create_engine(connection_url, pool_pre_ping=True, connect_args={"timeout": 5})
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT @@VERSION AS sql_version, DB_NAME() AS current_db")
            ).mappings().one()
            sql_version = str(row["sql_version"]).strip()
            current_db = str(row["current_db"]).strip()

            if "Microsoft SQL Server" not in sql_version:
                print("[FAIL] Hệ quản trị kết nối không phải Microsoft SQL Server!")
                return False

            print(f"[SQL SERVER] Database hiện tại: {current_db}")
            print(f"[SQL SERVER] Phiên bản:\n{sql_version}")
            print("[PASS] Microsoft SQL Server kết nối thành công.")
            return True
    except SQLAlchemyError as exc:
        err_msg = str(exc.orig) if getattr(exc, "orig", None) is not None else exc.__class__.__name__
        print(f"[FAIL] Không thể kết nối Microsoft SQL Server ({err_msg}).")
        if "4060" in err_msg:
            print(
                f"       Gợi ý: Hãy tạo database '{database}' trước trên SQL Server "
                f"(CREATE DATABASE [{database}];)."
            )
        return False
    finally:
        engine.dispose()


def check_mosquitto(cfg: Dict[str, str]) -> bool:
    """Kiểm tra kết nối xác thực và vòng lặp Pub/Sub QoS 1 trên Mosquitto với API VERSION2."""
    broker = cfg["MQTT_BROKER"]
    port = int(cfg["MQTT_PORT"])
    username = cfg["MQTT_USERNAME"]
    test_id = uuid.uuid4().hex[:12]
    topic = f"home/system/connection_check/{test_id}"
    expected_token = uuid.uuid4().hex

    print(f"[MOSQUITTO] Đang kết nối tới mqtt://{username}:***@{broker}:{port} ...")

    connected_event = threading.Event()
    subscribed_event = threading.Event()
    received_event = threading.Event()
    state: Dict[str, object] = {
        "connect_error": None,
        "received_ok": False,
    }

    client = mqtt.Client(
        CallbackAPIVersion.VERSION2,
        client_id=f"smarthome-check-{test_id}",
        clean_session=True,
    )
    client.username_pw_set(username=username, password=cfg["MQTT_PASSWORD"])

    def on_connect(
        _client: mqtt.Client,
        _userdata: object,
        _flags: mqtt.ConnectFlags,
        reason_code: mqtt.ReasonCode,
        _properties: object,
    ) -> None:
        if reason_code.is_failure:
            state["connect_error"] = f"Broker từ chối kết nối (reason_code={reason_code})"
        connected_event.set()

    def on_subscribe(
        _client: mqtt.Client,
        _userdata: object,
        _mid: int,
        reason_code_list: list,
        _properties: object,
    ) -> None:
        if any(rc.is_failure for rc in reason_code_list):
            state["connect_error"] = f"Subscribe thất bại: {reason_code_list}"
        subscribed_event.set()

    def on_message(
        _client: mqtt.Client,
        _userdata: object,
        msg: mqtt.MQTTMessage,
    ) -> None:
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as decode_err:
            state["connect_error"] = f"Payload MQTT không phải JSON hợp lệ: {decode_err}"
            received_event.set()
            return

        if payload.get("check_token") == expected_token:
            state["received_ok"] = True
            received_event.set()

    client.on_connect = on_connect
    client.on_subscribe = on_subscribe
    client.on_message = on_message

    try:
        client.connect(broker, port, keepalive=15)
        client.loop_start()

        if not connected_event.wait(timeout=5.0):
            print("[FAIL] Quá thời gian chờ kết nối tới Mosquitto (5.0s).")
            return False

        if state["connect_error"] is not None:
            print(f"[FAIL] Lỗi xác thực/kết nối Mosquitto: {state['connect_error']}")
            return False

        client.subscribe(topic, qos=1)
        if not subscribed_event.wait(timeout=3.0):
            print("[FAIL] Quá thời gian chờ xác nhận Subscribe từ Mosquitto.")
            return False

        if state["connect_error"] is not None:
            print(f"[FAIL] {state['connect_error']}")
            return False

        payload_bytes = json.dumps({"check_token": expected_token}).encode("utf-8")
        pub_info = client.publish(topic, payload=payload_bytes, qos=1, retain=False)
        pub_info.wait_for_publish(timeout=3.0)

        if not received_event.wait(timeout=3.0) or not state["received_ok"]:
            print("[FAIL] Không nhận lại được bản tin kiểm thử Pub/Sub QoS 1 từ Mosquitto.")
            return False

        print("[PASS] Mosquitto MQTT (CallbackAPIVersion.VERSION2) kết nối & Pub/Sub QoS 1 thành công.")
        return True
    except OSError as net_err:
        print(f"[FAIL] Lỗi mạng khi kết nối Mosquitto ({broker}:{port}): {net_err}")
        return False
    finally:
        client.loop_stop()
        try:
            client.disconnect()
        except OSError as disc_err:
            print(f"[WARN] Đóng socket MQTT: {disc_err}")


def main() -> int:
    print("=" * 70)
    print("KIỂM TRA KẾT NỐI HẠ TẦNG GIAI ĐOẠN 1 (SQL SERVER & MOSQUITTO)")
    print("=" * 70)

    try:
        cfg = get_validated_config()
    except (FileNotFoundError, ValueError) as cfg_err:
        print(f"[CONFIG ERROR] {cfg_err}")
        return 1

    sql_ok = check_sql_server(cfg)
    print("-" * 70)
    mqtt_ok = check_mosquitto(cfg)
    print("=" * 70)

    if sql_ok and mqtt_ok:
        print("KẾT QUẢ CHUNG: PASS (Cả Microsoft SQL Server và Mosquitto đều sẵn sàng!)")
        return 0

    print("KẾT QUẢ CHUNG: FAIL (Vui lòng kiểm tra mục báo lỗi ở trên.)")
    return 1


if __name__ == "__main__":
    sys.exit(main())

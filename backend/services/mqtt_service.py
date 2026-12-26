"""Dịch vụ MQTT (paho-mqtt CallbackAPIVersion.VERSION2), theo dõi LWT, Auto State và bộ đợi ACK 3.0s."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
import json
import logging
import math
import threading
from typing import Any, Dict, List, Optional, Set
import uuid

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion
from sqlalchemy import select

from backend.core.config import get_settings
from backend.core.database import SessionLocal
from backend.core.responses import AppException
from backend.core.socket_manager import socket_manager
from backend.core.timezone import now_vn
from backend.models.db_models import Device, DeviceHistory, PendingSuggestion, User

logger = logging.getLogger(__name__)


@dataclass
class _DeviceAckWaiter:
    req_id: str
    device_id: int
    event: threading.Event = field(default_factory=threading.Event)
    result: Optional[Dict[str, Any]] = None


@dataclass
class _AutoAckWaiter:
    req_id: str
    expected_types: Set[str]
    received_types: Set[str] = field(default_factory=set)
    event: threading.Event = field(default_factory=threading.Event)
    results: Dict[str, Dict[str, Any]] = field(default_factory=dict)


class MQTTService:
    """Quản lý kết nối Mosquitto, trạng thái esp32_online, auto_modes và đồng bộ ACK phần cứng."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._connected_event = threading.Event()
        self._client: Optional[mqtt.Client] = None

        self._mqtt_connected: bool = False
        self._esp32_online: bool = False
        self._esp32_ip: Optional[str] = None
        self._auto_modes: Dict[str, bool] = {"light": False, "fan": False}
        self._latest_sensors: Dict[int, Dict[str, Any]] = {}

        self._device_waiters: Dict[str, _DeviceAckWaiter] = {}
        self._auto_waiters: Dict[str, _AutoAckWaiter] = {}

    @property
    def mqtt_connected(self) -> bool:
        with self._lock:
            return self._mqtt_connected

    @property
    def esp32_online(self) -> bool:
        with self._lock:
            return self._esp32_online

    @property
    def esp32_ip(self) -> Optional[str]:
        with self._lock:
            return self._esp32_ip

    def get_auto_modes(self) -> Dict[str, bool]:
        with self._lock:
            return dict(self._auto_modes)

    def get_latest_sensors_cache(self) -> Dict[int, Dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._latest_sensors.items()}

    def is_esp32_ready(self) -> bool:
        with self._lock:
            return self._mqtt_connected and self._esp32_online

    def start(self, connect_timeout: float = 5.0) -> bool:
        """Khởi chạy paho-mqtt thread và đợi kết nối thành công tới Mosquitto."""
        cfg = get_settings()
        self._connected_event.clear()

        client_id = f"smarthome-backend-{uuid.uuid4().hex[:10]}"
        client = mqtt.Client(
            CallbackAPIVersion.VERSION2,
            client_id=client_id,
            clean_session=True,
        )
        client.username_pw_set(
            username=cfg.MQTT_USERNAME,
            password=cfg.MQTT_PASSWORD.get_secret_value(),
        )
        client.reconnect_delay_set(min_delay=1, max_delay=10)

        client.on_connect = self._on_connect
        client.on_disconnect = self._on_disconnect
        client.on_message = self._on_message

        self._client = client
        try:
            client.connect(cfg.MQTT_BROKER, cfg.MQTT_PORT, keepalive=30)
            client.loop_start()
        except OSError as exc:
            logger.error("Không thể mở socket tới Mosquitto (%s:%s): %s", cfg.MQTT_BROKER, cfg.MQTT_PORT, exc)
            return False

        connected = self._connected_event.wait(timeout=connect_timeout)
        if not connected:
            logger.warning("Chưa nhận được CONNACK từ Mosquitto sau %.1fs (sẽ tự động kết nối lại).", connect_timeout)
        return self.mqtt_connected

    def stop(self) -> None:
        """Đóng kết nối MQTT sạch sẽ khi FastAPI lifespan tắt."""
        client = self._client
        self._client = None
        with self._lock:
            self._mqtt_connected = False
            self._esp32_online = False

        if client is not None:
            client.loop_stop()
            try:
                client.disconnect()
            except OSError as exc:
                logger.debug("Đóng socket MQTT khi tắt server: %s", exc)

    # -----------------------------------------------------------------
    # Callbacks paho-mqtt (chạy trên network thread riêng)
    # -----------------------------------------------------------------
    def _on_connect(
        self,
        client: mqtt.Client,
        _userdata: Any,
        _flags: mqtt.ConnectFlags,
        reason_code: mqtt.ReasonCode,
        _properties: Any,
    ) -> None:
        if reason_code.is_failure:
            logger.error("Mosquitto từ chối kết nối: %s", reason_code)
            with self._lock:
                self._mqtt_connected = False
            self._connected_event.set()
            return

        with self._lock:
            self._mqtt_connected = True

        client.subscribe(
            [
                ("home/system/esp32/status", 1),
                ("home/state/device/+", 1),
                ("home/state/auto/+", 1),
                ("home/sensors/9", 0),
                ("home/sensors/10", 0),
            ]
        )
        self._connected_event.set()
        logger.info("Backend đã kết nối Mosquitto và đăng ký lắng nghe đầy đủ các nhánh home/#.")

    def _on_disconnect(
        self,
        _client: mqtt.Client,
        _userdata: Any,
        _flags: mqtt.DisconnectFlags,
        reason_code: mqtt.ReasonCode,
        _properties: Any,
    ) -> None:
        with self._lock:
            self._mqtt_connected = False
            self._esp32_online = False
        logger.warning("Mất kết nối tới Mosquitto (reason=%s).", reason_code)

    def _on_message(
        self,
        _client: mqtt.Client,
        _userdata: Any,
        msg: mqtt.MQTTMessage,
    ) -> None:
        topic = msg.topic
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            if not isinstance(payload, dict):
                logger.warning("Bỏ qua bản tin MQTT không phải JSON object trên %s", topic)
                return
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.warning("Payload JSON lỗi trên topic '%s': %s", topic, exc)
            return

        try:
            if topic == "home/system/esp32/status":
                self._handle_esp32_status(payload)
            elif topic.startswith("home/state/device/"):
                self._handle_device_state(topic, payload)
            elif topic.startswith("home/state/auto/"):
                self._handle_auto_state(topic, payload)
            elif topic == "home/sensors/9":
                self._handle_dht11_sensor(payload)
            elif topic == "home/sensors/10":
                self._handle_ldr_sensor(payload)
        except Exception as exc:
            logger.exception("Lỗi xử lý bản tin MQTT trên topic '%s': %s", topic, exc)

    # -----------------------------------------------------------------
    # Xử lý các nhánh bản tin từ ESP32 / Simulator
    # -----------------------------------------------------------------
    def _handle_esp32_status(self, payload: Dict[str, Any]) -> None:
        online = bool(payload.get("online", False))
        ip_addr = payload.get("ip")
        with self._lock:
            self._esp32_online = online
            self._esp32_ip = str(ip_addr) if ip_addr else (self._esp32_ip if online else None)

        event_payload = {
            "online": online,
            "timestamp": now_vn().isoformat(),
        }
        socket_manager.emit_from_thread("esp32_status", event_payload)
        logger.info("Trạng thái ESP32 cập nhật: online=%s", online)

    def _handle_device_state(self, topic: str, payload: Dict[str, Any]) -> None:
        try:
            topic_dev_id = int(topic.rsplit("/", 1)[-1])
        except ValueError:
            logger.warning("Topic thiết bị không hợp lệ: %s", topic)
            return

        device_id = int(payload.get("device_id", topic_dev_id))
        raw_state = str(payload.get("state", "")).strip().lower()
        raw_speed = payload.get("speed")
        source = str(payload.get("source", "mqtt")).strip() or "mqtt"
        req_id = payload.get("req_id")

        ts = now_vn()
        update_payload: Optional[Dict[str, Any]] = None

        with SessionLocal() as db:
            dev = db.get(Device, device_id)
            if dev is None:
                logger.warning("Nhận ACK cho device_id=%s không tồn tại trong DB.", device_id)
                return

            if dev.type == "fan":
                speed_val = int(raw_speed) if raw_speed is not None else int(raw_state or 0)
                speed_val = max(0, min(3, speed_val))
                dev.speed = speed_val
                dev.status = str(speed_val)
            elif dev.type == "door_lock":
                if raw_state in ("locked", "lock"):
                    dev.status = "locked"
                elif raw_state in ("unlocked", "unlock"):
                    dev.status = "unlocked"
                else:
                    logger.warning("Trạng thái cửa không hợp lệ: %s", raw_state)
                    return
                dev.speed = None
            else:
                if raw_state not in ("on", "off"):
                    logger.warning("Trạng thái thiết bị id=%s không hợp lệ: %s", device_id, raw_state)
                    return
                dev.status = raw_state
                dev.speed = None

            dev.last_source = source
            dev.updated_at = ts

            if source != "boot":
                db.add(
                    DeviceHistory(
                        device_id=dev.id,
                        value1=float(dev.speed) if dev.speed is not None else (1.0 if dev.status in ("on", "unlocked") else 0.0),
                        value2=None,
                        unit1="level" if dev.type == "fan" else "state",
                        unit2=None,
                        status_text=dev.status,
                        source=source,
                        timestamp=ts,
                    )
                )

            db.commit()

            update_payload = {
                "device_id": dev.id,
                "room_id": dev.room_id,
                "type": dev.type,
                "name": dev.name,
                "state": dev.status,
                "speed": dev.speed,
                "source": source,
                "updated_at": ts.isoformat(),
            }

        # Đánh thức waiter đang chờ ACK sau khi SQL Server đã commit xong
        with self._lock:
            matched_waiter: Optional[_DeviceAckWaiter] = None
            if isinstance(req_id, str) and req_id in self._device_waiters:
                matched_waiter = self._device_waiters.get(req_id)
            else:
                for candidate in self._device_waiters.values():
                    if candidate.device_id == device_id and not candidate.event.is_set():
                        matched_waiter = candidate
                        break

            if matched_waiter is not None:
                matched_waiter.result = update_payload
                matched_waiter.event.set()

        if update_payload is not None:
            socket_manager.emit_from_thread("device_update", update_payload)

    def _handle_auto_state(self, topic: str, payload: Dict[str, Any]) -> None:
        topic_type = topic.rsplit("/", 1)[-1].strip().lower()
        auto_type = str(payload.get("type", topic_type)).strip().lower()
        if auto_type not in ("light", "fan"):
            logger.warning("Loại auto không hợp lệ: %s", auto_type)
            return

        enabled = bool(payload.get("enabled", False))
        source = str(payload.get("source", "mqtt")).strip() or "mqtt"
        req_id = payload.get("req_id")

        event_payload = {
            "type": auto_type,
            "enabled": enabled,
            "source": source,
        }

        with self._lock:
            self._auto_modes[auto_type] = enabled

            matched_waiter: Optional[_AutoAckWaiter] = None
            if isinstance(req_id, str) and req_id in self._auto_waiters:
                matched_waiter = self._auto_waiters.get(req_id)
            else:
                for candidate in self._auto_waiters.values():
                    if auto_type in candidate.expected_types and not candidate.event.is_set():
                        matched_waiter = candidate
                        break

            if matched_waiter is not None:
                matched_waiter.received_types.add(auto_type)
                matched_waiter.results[auto_type] = event_payload
                if matched_waiter.expected_types.issubset(matched_waiter.received_types):
                    matched_waiter.event.set()

        socket_manager.emit_from_thread("auto_update", event_payload)

    def _handle_dht11_sensor(self, payload: Dict[str, Any]) -> None:
        raw_temp = payload.get("temp")
        raw_humi = payload.get("humi")
        if raw_temp is None or raw_humi is None:
            return

        try:
            temp = float(raw_temp)
            humi = float(raw_humi)
        except (TypeError, ValueError):
            return

        if math.isnan(temp) or math.isnan(humi):
            return
        if not (-10.0 <= temp <= 60.0) or not (0.0 <= humi <= 100.0):
            logger.warning("Bỏ qua giá trị DHT11 ngoài ngưỡng vật lý: temp=%s humi=%s", temp, humi)
            return

        temp_rounded = round(temp, 1)
        humi_rounded = round(humi, 1)
        ts = now_vn()

        with SessionLocal() as db:
            db.add(
                DeviceHistory(
                    device_id=9,
                    value1=temp_rounded,
                    value2=humi_rounded,
                    unit1="°C",
                    unit2="%",
                    status_text="online",
                    source="sensor",
                    timestamp=ts,
                )
            )
            self._maybe_create_hot_suggestion(db, temp_rounded, ts)
            db.commit()

        sensor_payload = {
            "device_id": 9,
            "type": "sensor",
            "value1": temp_rounded,
            "value2": humi_rounded,
            "unit1": "°C",
            "unit2": "%",
            "timestamp": ts.isoformat(),
        }
        with self._lock:
            self._latest_sensors[9] = sensor_payload

        socket_manager.emit_from_thread("sensor_update", sensor_payload)

    def _handle_ldr_sensor(self, payload: Dict[str, Any]) -> None:
        raw_adc = payload.get("adc")
        if raw_adc is None:
            return

        try:
            adc = int(round(float(raw_adc)))
        except (TypeError, ValueError):
            return

        if not (0 <= adc <= 4095):
            logger.warning("Bỏ qua giá trị ADC ngoài ngưỡng 0..4095: %s", adc)
            return

        light_pct = round(adc / 4095 * 100, 1)
        ts = now_vn()

        with SessionLocal() as db:
            db.add(
                DeviceHistory(
                    device_id=10,
                    value1=light_pct,
                    value2=float(adc),
                    unit1="%",
                    unit2="adc",
                    status_text="online",
                    source="sensor",
                    timestamp=ts,
                )
            )
            self._maybe_create_dark_yard_suggestion(db, adc, light_pct, ts)
            db.commit()

        sensor_payload = {
            "device_id": 10,
            "type": "light_sensor",
            "value1": light_pct,
            "value2": adc,
            "unit1": "%",
            "unit2": "adc",
            "timestamp": ts.isoformat(),
        }
        with self._lock:
            self._latest_sensors[10] = sensor_payload

        socket_manager.emit_from_thread("sensor_update", sensor_payload)

    def _maybe_create_hot_suggestion(self, db, temp: float, ts) -> None:
        """Tạo gợi ý bật Quạt Phòng Khách khi nhiệt độ >= 31.5°C mà Auto Fan & Quạt đang tắt."""
        if temp < 31.5 or self.get_auto_modes().get("fan", False):
            return
        fan = db.get(Device, 5)
        if fan is None or (fan.speed or 0) > 0:
            return

        users = db.scalars(select(User).where(User.is_active == True)).all()  # noqa: E712
        for u in users:
            active_existing = db.scalar(
                select(PendingSuggestion).where(
                    PendingSuggestion.user_id == u.id,
                    PendingSuggestion.suggestion_type == "high_temp_fan",
                    PendingSuggestion.status == "pending",
                    PendingSuggestion.expires_at > ts,
                )
            )
            if active_existing is None:
                db.add(
                    PendingSuggestion(
                        user_id=u.id,
                        suggestion_type="high_temp_fan",
                        title="Nhiệt độ phòng đang cao",
                        message=f"Nhiệt độ Phòng Khách hiện tại là {temp}°C. Bạn có muốn bật Quạt Phòng Khách mức 2 không?",
                        device_id=5,
                        action_payload=json.dumps({"device_id": 5, "speed": 2}),
                        status="pending",
                        expires_at=ts + timedelta(minutes=20),
                        created_at=ts,
                    )
                )

    def _maybe_create_dark_yard_suggestion(self, db, adc: int, light_pct: float, ts) -> None:
        """Tạo gợi ý bật Đèn Sân Vườn khi ánh sáng < 20% mà Auto Light & Đèn đang tắt."""
        if adc >= 820 or self.get_auto_modes().get("light", False):
            return
        yard_light = db.get(Device, 4)
        if yard_light is None or yard_light.status == "on":
            return

        users = db.scalars(select(User).where(User.is_active == True)).all()  # noqa: E712
        for u in users:
            active_existing = db.scalar(
                select(PendingSuggestion).where(
                    PendingSuggestion.user_id == u.id,
                    PendingSuggestion.suggestion_type == "low_light_yard",
                    PendingSuggestion.status == "pending",
                    PendingSuggestion.expires_at > ts,
                )
            )
            if active_existing is None:
                db.add(
                    PendingSuggestion(
                        user_id=u.id,
                        suggestion_type="low_light_yard",
                        title="Sân vườn đang tối",
                        message=f"Độ sáng ngoài sân chỉ còn {light_pct}%. Bạn có muốn bật Đèn Sân Vườn không?",
                        device_id=4,
                        action_payload=json.dumps({"device_id": 4, "state": "ON"}),
                        status="pending",
                        expires_at=ts + timedelta(minutes=20),
                        created_at=ts,
                    )
                )

    # -----------------------------------------------------------------
    # Hàm gửi lệnh Điều khiển đồng bộ kèm chờ ACK tối đa ACK_TIMEOUT_SEC
    # -----------------------------------------------------------------
    def build_device_mqtt_payload(
        self,
        dev_type: str,
        req_id: str,
        state: Optional[str] = None,
        speed: Optional[int] = None,
        action: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Chuẩn hóa payload MQTT theo đúng loại thiết bị trong docs/CONTRACT.md."""
        if dev_type in ("light", "buzzer"):
            if state is None:
                raise AppException(
                    400,
                    "VALIDATION_ERROR",
                    "Thiết bị đèn/loa yêu cầu trường 'state' ('ON' hoặc 'OFF').",
                )
            norm_state = state.strip().upper()
            if norm_state not in ("ON", "OFF"):
                raise AppException(400, "VALIDATION_ERROR", "Giá trị 'state' phải là 'ON' hoặc 'OFF'.")
            return {"req_id": req_id, "state": norm_state}

        if dev_type == "fan":
            resolved_speed = speed
            if resolved_speed is None and state is not None:
                norm_state = state.strip().upper()
                resolved_speed = 0 if norm_state == "OFF" else 2
            if resolved_speed is None or not (0 <= int(resolved_speed) <= 3):
                raise AppException(
                    400,
                    "VALIDATION_ERROR",
                    "Thiết bị quạt yêu cầu trường 'speed' nguyên từ 0 đến 3.",
                )
            return {"req_id": req_id, "speed": int(resolved_speed)}

        if dev_type == "door_lock":
            resolved_action = action
            if resolved_action is None and state is not None:
                st = state.strip().upper()
                if st in ("LOCK", "UNLOCK"):
                    resolved_action = st
            if resolved_action is None:
                raise AppException(
                    400,
                    "VALIDATION_ERROR",
                    "Cửa Chính yêu cầu trường 'action' ('LOCK' hoặc 'UNLOCK').",
                )
            norm_action = resolved_action.strip().upper()
            if norm_action not in ("LOCK", "UNLOCK"):
                raise AppException(
                    400, "VALIDATION_ERROR", "Giá trị 'action' phải là 'LOCK' hoặc 'UNLOCK'."
                )
            return {"req_id": req_id, "action": norm_action}

        raise AppException(
            400,
            "VALIDATION_ERROR",
            f"Thiết bị loại '{dev_type}' là cảm biến chỉ đọc, không hỗ trợ điều khiển.",
        )

    def send_device_command(
        self,
        device_id: int,
        state: Optional[str] = None,
        speed: Optional[int] = None,
        action: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Kiểm tra esp32_online, publish lệnh QoS 1 và chờ ACK tối đa ACK_TIMEOUT_SEC (3.0s)."""
        with SessionLocal() as db:
            dev = db.get(Device, device_id)
            if dev is None:
                raise AppException(404, "NOT_FOUND", f"Không tìm thấy thiết bị id={device_id}.")
            dev_type = dev.type

        req_id = str(uuid.uuid4())
        mqtt_payload = self.build_device_mqtt_payload(
            dev_type=dev_type,
            req_id=req_id,
            state=state,
            speed=speed,
            action=action,
        )

        # Quy tắc bất khả xâm phạm: esp32_online == False -> trả ngay 503, tuyệt đối không publish
        if not self.is_esp32_ready() or self._client is None:
            raise AppException(
                503,
                "ESP32_OFFLINE",
                "ESP32 hiện đang ngoại tuyến (offline), lệnh điều khiển không được gửi.",
            )

        waiter = _DeviceAckWaiter(req_id=req_id, device_id=device_id)
        with self._lock:
            self._device_waiters[req_id] = waiter

        topic = f"home/control/device/{device_id}"
        timeout_sec = get_settings().ACK_TIMEOUT_SEC

        try:
            encoded = json.dumps(mqtt_payload).encode("utf-8")
            pub_info = self._client.publish(topic, payload=encoded, qos=1, retain=False)
            if pub_info.rc != mqtt.MQTT_ERR_SUCCESS:
                raise AppException(
                    503,
                    "ESP32_OFFLINE",
                    f"Không thể gửi bản tin tới MQTT Broker (rc={pub_info.rc}).",
                )

            ack_received = waiter.event.wait(timeout=timeout_sec)
            if not ack_received or waiter.result is None:
                raise AppException(
                    504,
                    "ESP32_ACK_TIMEOUT",
                    f"Không nhận được phản hồi ACK từ ESP32 cho thiết bị id={device_id} sau {timeout_sec:.1f} giây.",
                )
            return waiter.result
        finally:
            with self._lock:
                self._device_waiters.pop(req_id, None)

    def send_auto_command(self, auto_type: str, enabled: bool) -> Dict[str, Any]:
        """Bật/tắt chế độ Auto (light | fan | all) kèm chờ ACK từ ESP32."""
        norm_type = auto_type.strip().lower()
        if norm_type not in ("light", "fan", "all"):
            raise AppException(
                400,
                "VALIDATION_ERROR",
                "Tham số auto_type phải thuộc 'light', 'fan' hoặc 'all'.",
            )

        if not self.is_esp32_ready() or self._client is None:
            raise AppException(
                503,
                "ESP32_OFFLINE",
                "ESP32 hiện đang ngoại tuyến (offline), không thể đổi chế độ Auto.",
            )

        req_id = str(uuid.uuid4())
        expected: Set[str] = {"light", "fan"} if norm_type == "all" else {norm_type}
        waiter = _AutoAckWaiter(req_id=req_id, expected_types=expected)

        with self._lock:
            self._auto_waiters[req_id] = waiter

        topic = f"home/control/auto/{norm_type}"
        timeout_sec = get_settings().ACK_TIMEOUT_SEC

        try:
            encoded = json.dumps({"req_id": req_id, "enabled": bool(enabled)}).encode("utf-8")
            pub_info = self._client.publish(topic, payload=encoded, qos=1, retain=False)
            if pub_info.rc != mqtt.MQTT_ERR_SUCCESS:
                raise AppException(
                    503,
                    "ESP32_OFFLINE",
                    f"Không thể gửi lệnh Auto tới MQTT Broker (rc={pub_info.rc}).",
                )

            ack_received = waiter.event.wait(timeout=timeout_sec)
            if not ack_received:
                raise AppException(
                    504,
                    "ESP32_ACK_TIMEOUT",
                    f"Không nhận được phản hồi ACK chế độ Auto '{norm_type}' sau {timeout_sec:.1f} giây.",
                )
            return {
                "requested_type": norm_type,
                "enabled": bool(enabled),
                "auto_modes": self.get_auto_modes(),
            }
        finally:
            with self._lock:
                self._auto_waiters.pop(req_id, None)


mqtt_service = MQTTService()

"""Bộ giả lập phần cứng ESP32 chuẩn 100% docs/CONTRACT.md.

Cách chạy từ thư mục gốc dự án:
    python -m simulator.esp32_sim

Tính năng:
- Kết nối Mosquitto với clean_session=True, CallbackAPIVersion.VERSION2 và LWT {"online": false}.
- Phản hồi ACK kèm req_id cho home/control/device/# và home/control/auto/#.
- Tự động tắt Auto tương ứng (source="manual_override") khi có lệnh tay vào id=4 hoặc id=5.
- Thuật toán Auto Light (2 chu kỳ 10s + hysteresis 1024..1433 + cooldown 30s) & Auto Fan (cooldown 30s).
- Failsafe phần cứng tự ngắt Loa Báo Thức (id=12) sau tối đa 65 giây (source="failsafe").
- Gửi dữ liệu cảm biến DHT11 (home/sensors/9) & LDR (home/sensors/10) mỗi 5 giây.
- Phím tắt bàn phím trong PowerShell:
    [1] : Bấm nút cứng GPIO 23 -> Đảo trạng thái Đèn Phòng Khách (id=1)
    [2] : Bấm nút cứng GPIO 27 -> Đảo trạng thái Cửa Chính (id=11)
    [+] / [-] : Tăng / giảm nhiệt độ giả lập DHT11 (±1.0°C)
    [d] / [b] : Giả lập trời tối (adc=600) / trời sáng (adc=2500) cho LDR
    [s] : In bảng trạng thái hiện tại của 12 thiết bị & Auto Mode
    [q] : Ngắt kết nối (gửi online=false) và thoát
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import sys
import threading
import time
from typing import Any, Dict, Optional
import uuid

import paho.mqtt.client as mqtt
from paho.mqtt.enums import CallbackAPIVersion

from backend.core.config import get_settings

if os.name == "nt":
    import msvcrt
else:
    msvcrt = None  # type: ignore[assignment]

SENSOR_PUBLISH_INTERVAL_SEC = 5.0
BUZZER_FAILSAFE_MAX_SEC = 65.0
AUTO_COOLDOWN_SEC = 30.0


class ESP32Simulator:
    """Mô phỏng đầy đủ trạng thái GPIO, LEDC PWM, Servo, Buzzer, Cảm biến và Auto Mode của ESP32."""

    def __init__(self, enable_keyboard: bool = True, simulate_no_ack: bool = False) -> None:
        self.cfg = get_settings()
        self.enable_keyboard = enable_keyboard and (msvcrt is not None) and sys.stdin.isatty()
        self.simulate_no_ack = simulate_no_ack

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._connected_event = threading.Event()

        # Trạng thái 10 thiết bị chấp hành (1..8, 11, 12)
        self.devices: Dict[int, Dict[str, Any]] = {
            1: {"name": "Đèn Phòng Khách", "type": "light", "state": "off", "speed": None},
            2: {"name": "Đèn Phòng Ngủ", "type": "light", "state": "off", "speed": None},
            3: {"name": "Đèn Bếp", "type": "light", "state": "off", "speed": None},
            4: {"name": "Đèn Sân Vườn", "type": "light", "state": "off", "speed": None},
            5: {"name": "Quạt Phòng Khách", "type": "fan", "state": "0", "speed": 0},
            6: {"name": "Quạt Phòng Ngủ", "type": "fan", "state": "0", "speed": 0},
            7: {"name": "Quạt Bếp", "type": "fan", "state": "0", "speed": 0},
            8: {"name": "Quạt Thông Gió", "type": "fan", "state": "0", "speed": 0},
            11: {"name": "Cửa Chính", "type": "door_lock", "state": "locked", "speed": None},
            12: {"name": "Loa Báo Thức", "type": "buzzer", "state": "off", "speed": None},
        }

        self.auto_modes: Dict[str, bool] = {"light": False, "fan": False}

        # Giá trị cảm biến giả lập ban đầu
        self.sim_temp: float = 29.0
        self.sim_humi: float = 65.0
        self.sim_adc: int = 2500

        # Bộ đếm Auto Mode & Failsafe
        self._dark_cycles: int = 0
        self._bright_cycles: int = 0
        self._last_auto_light_ts: float = 0.0
        self._last_auto_fan_ts: float = 0.0
        self._buzzer_on_since: Optional[float] = None

        client_id = f"esp32-sim-{uuid.uuid4().hex[:8]}"
        # BẮT BUỘC clean_session=True để không nhận lại lệnh mở cửa cũ sau khi rớt mạng
        self.client = mqtt.Client(
            CallbackAPIVersion.VERSION2,
            client_id=client_id,
            clean_session=True,
        )
        self.client.username_pw_set(
            username=self.cfg.MQTT_USERNAME,
            password=self.cfg.MQTT_PASSWORD.get_secret_value(),
        )
        # Đăng ký LWT trước khi connect
        self.client.will_set(
            "home/system/esp32/status",
            payload=json.dumps({"online": False}),
            qos=1,
            retain=True,
        )
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    # -----------------------------------------------------------------
    # MQTT Callbacks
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
            print(f"[ESP32-SIM] Kết nối Mosquitto thất bại: {reason_code}", flush=True)
            self._connected_event.set()
            return

        print(
            f"[ESP32-SIM] Đã kết nối Mosquitto ({self.cfg.MQTT_BROKER}:{self.cfg.MQTT_PORT}) "
            "với clean_session=True.",
            flush=True,
        )
        client.subscribe(
            [
                ("home/control/device/+", 1),
                ("home/control/auto/+", 1),
            ]
        )

        # Báo trạng thái Online + đồng bộ toàn bộ state ban đầu (source="boot")
        client.publish(
            "home/system/esp32/status",
            payload=json.dumps({"online": True, "ip": "127.0.0.1"}),
            qos=1,
            retain=True,
        )
        with self._lock:
            for dev_id in sorted(self.devices.keys()):
                self._publish_device_ack(dev_id=dev_id, req_id=None, source="boot")
            for auto_type in ("light", "fan"):
                self._publish_auto_ack(auto_type=auto_type, req_id=None, source="boot")

        self._connected_event.set()

    def _on_disconnect(
        self,
        _client: mqtt.Client,
        _userdata: Any,
        _flags: mqtt.DisconnectFlags,
        reason_code: mqtt.ReasonCode,
        _properties: Any,
    ) -> None:
        if not self._stop_event.is_set():
            print(f"[ESP32-SIM] Mất kết nối MQTT ({reason_code}), đang tự kết nối lại...", flush=True)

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
                return
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            print(f"[ESP32-SIM] Lỗi giải mã JSON trên {topic}: {exc}", flush=True)
            return

        if self.simulate_no_ack:
            print(f"[ESP32-SIM] (Chế độ test timeout) Bỏ qua phản hồi ACK cho {topic}", flush=True)
            return

        if topic.startswith("home/control/device/"):
            self._handle_device_command(topic, payload)
        elif topic.startswith("home/control/auto/"):
            self._handle_auto_command(topic, payload)

    # -----------------------------------------------------------------
    # Xử lý Lệnh Điều Khiển & Phản Hồi ACK
    # -----------------------------------------------------------------
    def _publish_device_ack(
        self,
        dev_id: int,
        req_id: Optional[str],
        source: str,
    ) -> None:
        dev = self.devices[dev_id]
        ack_payload = {
            "req_id": req_id,
            "device_id": dev_id,
            "state": dev["state"],
            "speed": dev["speed"],
            "source": source,
        }
        self.client.publish(
            f"home/state/device/{dev_id}",
            payload=json.dumps(ack_payload),
            qos=1,
            retain=True,
        )

    def _publish_auto_ack(
        self,
        auto_type: str,
        req_id: Optional[str],
        source: str,
    ) -> None:
        ack_payload = {
            "req_id": req_id,
            "type": auto_type,
            "enabled": self.auto_modes[auto_type],
            "source": source,
        }
        self.client.publish(
            f"home/state/auto/{auto_type}",
            payload=json.dumps(ack_payload),
            qos=1,
            retain=True,
        )

    def _check_manual_override(self, dev_id: int) -> None:
        """Tự tắt Auto tương ứng nếu người dùng điều khiển tay vào id=4 hoặc id=5."""
        if dev_id == 4 and self.auto_modes["light"]:
            self.auto_modes["light"] = False
            self._dark_cycles = 0
            self._bright_cycles = 0
            self._publish_auto_ack("light", req_id=None, source="manual_override")
            print("[ESP32-SIM] Manual override -> Đã tự tắt Auto Light (id=4).", flush=True)
        elif dev_id == 5 and self.auto_modes["fan"]:
            self.auto_modes["fan"] = False
            self._publish_auto_ack("fan", req_id=None, source="manual_override")
            print("[ESP32-SIM] Manual override -> Đã tự tắt Auto Fan (id=5).", flush=True)

    def _handle_device_command(self, topic: str, payload: Dict[str, Any]) -> None:
        try:
            dev_id = int(topic.rsplit("/", 1)[-1])
        except ValueError:
            return

        req_id = payload.get("req_id")
        with self._lock:
            dev = self.devices.get(dev_id)
            if dev is None:
                print(f"[ESP32-SIM] Bỏ qua lệnh cho device_id={dev_id} không hợp lệ.", flush=True)
                return

            dev_type = dev["type"]
            if dev_type in ("light", "buzzer"):
                raw_state = str(payload.get("state", "")).strip().upper()
                if raw_state not in ("ON", "OFF"):
                    return
                new_state = raw_state.lower()
                dev["state"] = new_state
                if dev_id == 12:
                    self._buzzer_on_since = time.monotonic() if new_state == "on" else None
            elif dev_type == "fan":
                if "speed" not in payload:
                    return
                spd = max(0, min(3, int(payload["speed"])))
                dev["speed"] = spd
                dev["state"] = str(spd)
            elif dev_type == "door_lock":
                raw_action = str(payload.get("action", "")).strip().upper()
                if raw_action == "LOCK":
                    dev["state"] = "locked"
                elif raw_action == "UNLOCK":
                    dev["state"] = "unlocked"
                else:
                    return

            self._check_manual_override(dev_id)
            self._publish_device_ack(dev_id=dev_id, req_id=req_id, source="mqtt")
            print(
                f"[ESP32-SIM] ACK [mqtt] id={dev_id} ({dev['name']}) -> state={dev['state']} "
                f"speed={dev['speed']} req_id={req_id}",
                flush=True,
            )

    def _handle_auto_command(self, topic: str, payload: Dict[str, Any]) -> None:
        auto_type = topic.rsplit("/", 1)[-1].strip().lower()
        enabled = bool(payload.get("enabled", False))
        req_id = payload.get("req_id")

        with self._lock:
            if auto_type in ("light", "all"):
                self.auto_modes["light"] = enabled
                self._dark_cycles = 0
                self._bright_cycles = 0
                self._publish_auto_ack("light", req_id=req_id, source="mqtt")
            if auto_type in ("fan", "all"):
                self.auto_modes["fan"] = enabled
                self._publish_auto_ack("fan", req_id=req_id, source="mqtt")

        print(f"[ESP32-SIM] ACK Auto Mode '{auto_type}' -> enabled={enabled}", flush=True)

    # -----------------------------------------------------------------
    # Nút nhấn vật lý, Cảm biến định kỳ 5s, Auto Mode & Failsafe 65s
    # -----------------------------------------------------------------
    def press_physical_button(self, gpio_pin: int) -> None:
        """Giả lập bấm nút cứng GPIO 23 (Đèn Phòng Khách id=1) hoặc GPIO 27 (Cửa Chính id=11)."""
        with self._lock:
            if gpio_pin == 23:
                dev = self.devices[1]
                dev["state"] = "off" if dev["state"] == "on" else "on"
                self._publish_device_ack(dev_id=1, req_id=None, source="button")
                print(
                    f"[ESP32-SIM] [BUTTON GPIO 23] Đèn Phòng Khách (id=1) -> {dev['state']}",
                    flush=True,
                )
            elif gpio_pin == 27:
                dev = self.devices[11]
                dev["state"] = "unlocked" if dev["state"] == "locked" else "locked"
                self._publish_device_ack(dev_id=11, req_id=None, source="button")
                print(
                    f"[ESP32-SIM] [BUTTON GPIO 27] Cửa Chính (id=11) -> {dev['state']}",
                    flush=True,
                )

    def _check_buzzer_failsafe(self) -> None:
        with self._lock:
            if (
                self.devices[12]["state"] == "on"
                and self._buzzer_on_since is not None
                and (time.monotonic() - self._buzzer_on_since) >= BUZZER_FAILSAFE_MAX_SEC
            ):
                self.devices[12]["state"] = "off"
                self._buzzer_on_since = None
                self._publish_device_ack(dev_id=12, req_id=None, source="failsafe")
                print(
                    "[ESP32-SIM] [FAILSAFE 65s] Tự động ngắt Loa Báo Thức (id=12) để bảo vệ phần cứng!",
                    flush=True,
                )

    def _publish_sensors_and_evaluate_auto(self) -> None:
        with self._lock:
            # Dao động nhiễu vi mô tự nhiên ±0.1°C / ±0.3% / ±8 ADC
            temp_val = round(max(-10.0, min(60.0, self.sim_temp + random.uniform(-0.1, 0.1))), 1)
            humi_val = round(max(0.0, min(100.0, self.sim_humi + random.uniform(-0.3, 0.3))), 1)
            adc_val = max(0, min(4095, int(self.sim_adc + random.randint(-8, 8))))

            self.client.publish(
                "home/sensors/9",
                payload=json.dumps({"temp": temp_val, "humi": humi_val}),
                qos=0,
                retain=False,
            )
            self.client.publish(
                "home/sensors/10",
                payload=json.dumps({"adc": adc_val}),
                qos=0,
                retain=False,
            )

            now_mono = time.monotonic()

            # Luật Auto Light (quản lý Đèn Sân Vườn id=4):
            # Bật khi adc < 1024 trong 2 chu kỳ liên tiếp (10s); tắt khi adc > 1433 trong 2 chu kỳ; cooldown 30s
            if self.auto_modes["light"]:
                if adc_val < 1024:
                    self._dark_cycles += 1
                    self._bright_cycles = 0
                elif adc_val > 1433:
                    self._bright_cycles += 1
                    self._dark_cycles = 0
                else:
                    self._dark_cycles = 0
                    self._bright_cycles = 0

                if (now_mono - self._last_auto_light_ts) >= AUTO_COOLDOWN_SEC:
                    if self._dark_cycles >= 2 and self.devices[4]["state"] != "on":
                        self.devices[4]["state"] = "on"
                        self._last_auto_light_ts = now_mono
                        self._publish_device_ack(dev_id=4, req_id=None, source="auto")
                        print(f"[ESP32-SIM] [AUTO LIGHT] adc={adc_val} (<1024 x2) -> Bật Đèn Sân Vườn", flush=True)
                    elif self._bright_cycles >= 2 and self.devices[4]["state"] != "off":
                        self.devices[4]["state"] = "off"
                        self._last_auto_light_ts = now_mono
                        self._publish_device_ack(dev_id=4, req_id=None, source="auto")
                        print(f"[ESP32-SIM] [AUTO LIGHT] adc={adc_val} (>1433 x2) -> Tắt Đèn Sân Vườn", flush=True)

            # Luật Auto Fan (quản lý Quạt Phòng Khách id=5):
            # Bật speed=2 khi temp >= 31.0°C; tắt speed=0 khi temp <= 28.5°C; cooldown 30s
            if self.auto_modes["fan"] and (now_mono - self._last_auto_fan_ts) >= AUTO_COOLDOWN_SEC:
                if temp_val >= 31.0 and self.devices[5]["speed"] != 2:
                    self.devices[5]["speed"] = 2
                    self.devices[5]["state"] = "2"
                    self._last_auto_fan_ts = now_mono
                    self._publish_device_ack(dev_id=5, req_id=None, source="auto")
                    print(f"[ESP32-SIM] [AUTO FAN] temp={temp_val}°C (>=31.0) -> Bật Quạt Phòng Khách mức 2", flush=True)
                elif temp_val <= 28.5 and self.devices[5]["speed"] != 0:
                    self.devices[5]["speed"] = 0
                    self.devices[5]["state"] = "0"
                    self._last_auto_fan_ts = now_mono
                    self._publish_device_ack(dev_id=5, req_id=None, source="auto")
                    print(f"[ESP32-SIM] [AUTO FAN] temp={temp_val}°C (<=28.5) -> Tắt Quạt Phòng Khách", flush=True)

    def print_status_table(self) -> None:
        with self._lock:
            print("\n" + "=" * 68, flush=True)
            print(
                f"TRẠNG THÁI ESP32 SIMULATOR | Temp={self.sim_temp:.1f}°C Humi={self.sim_humi:.1f}% "
                f"ADC={self.sim_adc} | Auto={self.auto_modes}",
                flush=True,
            )
            print("-" * 68, flush=True)
            for dev_id in sorted(self.devices.keys()):
                d = self.devices[dev_id]
                print(
                    f"  ID {dev_id:2d} | {d['name']:<20} | type={d['type']:<10} | "
                    f"state={d['state']:<8} | speed={str(d['speed'])}",
                    flush=True,
                )
            print("=" * 68 + "\n", flush=True)

    def _poll_keyboard(self) -> None:
        if not self.enable_keyboard or msvcrt is None:
            return
        while msvcrt.kbhit():
            ch = msvcrt.getwch()
            if ch == "1":
                self.press_physical_button(23)
            elif ch == "2":
                self.press_physical_button(27)
            elif ch == "+":
                self.sim_temp = min(55.0, round(self.sim_temp + 1.0, 1))
                print(f"[ESP32-SIM] Nhiệt độ giả lập tăng lên: {self.sim_temp:.1f}°C", flush=True)
            elif ch == "-":
                self.sim_temp = max(10.0, round(self.sim_temp - 1.0, 1))
                print(f"[ESP32-SIM] Nhiệt độ giả lập giảm xuống: {self.sim_temp:.1f}°C", flush=True)
            elif ch in ("d", "D"):
                self.sim_adc = 600
                print("[ESP32-SIM] LDR giả lập trời tối: adc=600 (~14.6%)", flush=True)
            elif ch in ("b", "B"):
                self.sim_adc = 2500
                print("[ESP32-SIM] LDR giả lập trời sáng: adc=2500 (~61.1%)", flush=True)
            elif ch in ("s", "S"):
                self.print_status_table()
            elif ch in ("q", "Q"):
                print("[ESP32-SIM] Nhận lệnh thoát từ bàn phím...", flush=True)
                self._stop_event.set()

    def start(self) -> int:
        print("=" * 68, flush=True)
        print("KHỞI ĐỘNG BỘ GIẢ LẬP PHẦN CỨNG ESP32 (simulator.esp32_sim)", flush=True)
        if self.enable_keyboard:
            print(
                "Phím tắt: [1] Nút Đèn GPIO23 | [2] Nút Cửa GPIO27 | [+/-] Nhiệt độ | "
                "[d/b] Tối/Sáng | [s] Xem bảng | [q] Thoát",
                flush=True,
            )
        print("=" * 68, flush=True)

        try:
            self.client.connect(self.cfg.MQTT_BROKER, self.cfg.MQTT_PORT, keepalive=15)
            self.client.loop_start()
        except OSError as exc:
            print(f"[ESP32-SIM] Không thể kết nối Mosquitto: {exc}", flush=True)
            return 1

        if not self._connected_event.wait(timeout=5.0):
            print("[ESP32-SIM] Quá thời gian chờ kết nối tới Mosquitto.", flush=True)
            self.stop()
            return 1

        last_sensor_ts = 0.0
        try:
            while not self._stop_event.is_set():
                now_mono = time.monotonic()
                self._check_buzzer_failsafe()
                self._poll_keyboard()

                if (now_mono - last_sensor_ts) >= SENSOR_PUBLISH_INTERVAL_SEC:
                    self._publish_sensors_and_evaluate_auto()
                    last_sensor_ts = now_mono

                self._stop_event.wait(timeout=0.15)
        except KeyboardInterrupt:
            print("\n[ESP32-SIM] Nhận tín hiệu Ctrl+C, đang ngắt kết nối an toàn...", flush=True)
        finally:
            self.stop()
        return 0

    def stop(self) -> None:
        self._stop_event.set()
        try:
            pub = self.client.publish(
                "home/system/esp32/status",
                payload=json.dumps({"online": False}),
                qos=1,
                retain=True,
            )
            pub.wait_for_publish(timeout=2.0)
        except (OSError, RuntimeError, ValueError) as pub_err:
            print(f"[ESP32-SIM] Không gửi được bản tin offline cuối khi tắt: {pub_err}", flush=True)

        self.client.loop_stop()
        try:
            self.client.disconnect()
        except OSError as disc_err:
            print(f"[ESP32-SIM] Đóng socket MQTT: {disc_err}", flush=True)
        print("[ESP32-SIM] Đã đóng kết nối và gửi trạng thái online=false.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Bộ giả lập mạch ESP32 Nhà Thông Minh.")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Chạy chế độ nền không đọc phím tắt từ console.",
    )
    parser.add_argument(
        "--no-ack",
        action="store_true",
        help="Chế độ kiểm thử lỗi 504 ESP32_ACK_TIMEOUT (nhận lệnh nhưng không gửi ACK).",
    )
    args = parser.parse_args()

    sim = ESP32Simulator(enable_keyboard=not args.headless, simulate_no_ack=args.no_ack)

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        sim._stop_event.set()

    signal.signal(signal.SIGTERM, _handle_sigterm)
    signal.signal(signal.SIGINT, _handle_sigterm)
    return sim.start()


if __name__ == "__main__":
    sys.exit(main())

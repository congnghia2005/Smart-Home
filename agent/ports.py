"""Interface HomeActionPort chống phụ thuộc vòng giữa agent/ và backend/.

QUY TẮC BẤT KHẢ XÂM PHẠM (AGENTS.md Mục 2):
- File này và toàn bộ package agent/ TUYỆT ĐỐI KHÔNG được import bất kỳ module nào từ backend/.
- Chỉ sử dụng kiểu dữ liệu chuẩn của Python (abc, dataclasses, datetime, typing).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class DeviceSnapshot:
    id: int
    name: str
    room_id: int
    room_name: str
    room_slug: str
    type: str
    status: str
    speed: Optional[int] = None
    updated_at_iso: str = ""


@dataclass(frozen=True)
class SensorSnapshot:
    device_id: int
    name: str
    room_name: str
    value1: Optional[float]
    value2: Optional[float]
    unit1: Optional[str]
    unit2: Optional[str]
    timestamp_iso: Optional[str] = None


@dataclass(frozen=True)
class ScheduleSnapshot:
    id: int
    device_id: int
    device_name: str
    command: str
    trigger_time_iso: str
    status: str


@dataclass(frozen=True)
class AlarmSnapshot:
    id: str
    label: str
    time: str
    repeat_mode: str
    enabled: bool


@dataclass(frozen=True)
class ActionResult:
    ok: bool
    error_code: Optional[str] = None
    message: str = ""
    data: Dict[str, Any] = field(default_factory=dict)


class HomeActionPort(ABC):
    """Cổng giao tiếp trừu tượng để DialogManager đọc trạng thái & điều khiển Nhà Thông Minh."""

    @abstractmethod
    def is_esp32_online(self) -> bool:
        """Kiểm tra mạch ESP32 hiện đang online hay offline."""

    @abstractmethod
    def list_devices(
        self,
        room_slug: Optional[str] = None,
        device_type: Optional[str] = None,
    ) -> List[DeviceSnapshot]:
        """Lấy danh sách thiết bị từ cơ sở dữ liệu (có thể lọc theo phòng hoặc loại)."""

    @abstractmethod
    def get_latest_sensors(self) -> Dict[int, SensorSnapshot]:
        """Lấy số đo mới nhất của cảm biến nhiệt ẩm (id=9) và ánh sáng (id=10)."""

    @abstractmethod
    def get_auto_modes(self) -> Dict[str, bool]:
        """Lấy trạng thái hiện tại của Auto Light và Auto Fan."""

    @abstractmethod
    def control_device(
        self,
        device_id: int,
        state: Optional[str] = None,
        speed: Optional[int] = None,
        action: Optional[str] = None,
    ) -> ActionResult:
        """Gửi lệnh điều khiển đơn lẻ tới thiết bị và chờ ACK từ ESP32."""

    @abstractmethod
    def control_bulk(self, commands: List[Dict[str, Any]]) -> List[ActionResult]:
        """Gửi chuỗi lệnh điều khiển hàng loạt (ví dụ chế độ đi ngủ hoặc tắt toàn bộ quạt)."""

    @abstractmethod
    def control_auto_mode(self, auto_type: str, enabled: bool) -> ActionResult:
        """Bật/tắt chế độ tự động ('light' | 'fan' | 'all')."""

    @abstractmethod
    def create_schedule(
        self,
        user_id: int,
        device_id: int,
        command: str,
        trigger_time: datetime,
    ) -> ActionResult:
        """Tạo lịch hẹn giờ điều khiển thiết bị mới."""

    @abstractmethod
    def list_schedules(self, user_id: Optional[int] = None) -> List[ScheduleSnapshot]:
        """Lấy danh sách lịch hẹn giờ đang chờ thực thi."""

    @abstractmethod
    def create_alarm(
        self,
        user_id: int,
        time_hhmm: str,
        label: str,
        repeat_mode: str = "once",
    ) -> ActionResult:
        """Tạo báo thức mới (repeat_mode thuộc once | daily | weekdays)."""

    @abstractmethod
    def list_alarms(self, user_id: Optional[int] = None) -> List[AlarmSnapshot]:
        """Lấy danh sách các báo thức đang bật."""

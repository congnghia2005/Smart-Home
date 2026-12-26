"""Hiện thực BackendHomeService(HomeActionPort) nối tầng AI với SQL Server và MQTT ACK Waiter."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import desc, select
from sqlalchemy.orm import joinedload

from agent.ports import (
    ActionResult,
    AlarmSnapshot,
    DeviceSnapshot,
    HomeActionPort,
    ScheduleSnapshot,
    SensorSnapshot,
)
from backend.core.database import SessionLocal
from backend.core.responses import AppException
from backend.core.socket_manager import socket_manager
from backend.core.timezone import ensure_vn_tz, now_vn
from backend.models.db_models import Alarm, Device, DeviceHistory, Room, Schedule
from backend.services.mqtt_service import MQTTService, mqtt_service


class BackendHomeService(HomeActionPort):
    """Adapter tầng Backend hiện thực HomeActionPort được truyền (DI) vào SmartHomePipeline."""

    def __init__(self, mqtt_svc: MQTTService = mqtt_service) -> None:
        self._mqtt_svc = mqtt_svc

    def is_esp32_online(self) -> bool:
        return self._mqtt_svc.is_esp32_ready()

    def list_devices(
        self,
        room_slug: Optional[str] = None,
        device_type: Optional[str] = None,
    ) -> List[DeviceSnapshot]:
        with SessionLocal() as db:
            stmt = select(Device).options(joinedload(Device.room)).order_by(Device.id.asc())
            if room_slug:
                stmt = stmt.join(Device.room).where(Room.slug == room_slug)
            if device_type:
                stmt = stmt.where(Device.type == device_type)

            rows = db.scalars(stmt).all()
            return [
                DeviceSnapshot(
                    id=d.id,
                    name=d.name,
                    room_id=d.room_id,
                    room_name=d.room.name if d.room else "",
                    room_slug=d.room.slug if d.room else "",
                    type=d.type,
                    status=d.status,
                    speed=d.speed,
                    updated_at_iso=d.updated_at.isoformat() if d.updated_at else "",
                )
                for d in rows
            ]

    def get_latest_sensors(self) -> Dict[int, SensorSnapshot]:
        snapshots: Dict[int, SensorSnapshot] = {}
        with SessionLocal() as db:
            for sensor_id in (9, 10):
                dev = db.scalar(
                    select(Device)
                    .options(joinedload(Device.room))
                    .where(Device.id == sensor_id)
                )
                if dev is None:
                    continue
                latest = db.scalar(
                    select(DeviceHistory)
                    .where(DeviceHistory.device_id == sensor_id)
                    .order_by(desc(DeviceHistory.timestamp))
                    .limit(1)
                )
                snapshots[sensor_id] = SensorSnapshot(
                    device_id=sensor_id,
                    name=dev.name,
                    room_name=dev.room.name if dev.room else "",
                    value1=latest.value1 if latest else None,
                    value2=latest.value2 if latest else None,
                    unit1=latest.unit1 if latest else ("°C" if sensor_id == 9 else "%"),
                    unit2=latest.unit2 if latest else ("%" if sensor_id == 9 else "adc"),
                    timestamp_iso=latest.timestamp.isoformat() if latest and latest.timestamp else None,
                )
        return snapshots

    def get_auto_modes(self) -> Dict[str, bool]:
        return self._mqtt_svc.get_auto_modes()

    def control_device(
        self,
        device_id: int,
        state: Optional[str] = None,
        speed: Optional[int] = None,
        action: Optional[str] = None,
    ) -> ActionResult:
        try:
            data = self._mqtt_svc.send_device_command(
                device_id=device_id,
                state=state,
                speed=speed,
                action=action,
            )
            return ActionResult(ok=True, error_code=None, message="OK", data=data)
        except AppException as exc:
            return ActionResult(
                ok=False,
                error_code=exc.error_code,
                message=exc.message,
                data={},
            )

    def control_bulk(self, commands: List[Dict[str, Any]]) -> List[ActionResult]:
        results: List[ActionResult] = []
        for cmd in commands:
            results.append(
                self.control_device(
                    device_id=int(cmd["device_id"]),
                    state=cmd.get("state"),
                    speed=cmd.get("speed"),
                    action=cmd.get("action"),
                )
            )
        return results

    def control_auto_mode(self, auto_type: str, enabled: bool) -> ActionResult:
        try:
            data = self._mqtt_svc.send_auto_command(auto_type=auto_type, enabled=enabled)
            return ActionResult(ok=True, error_code=None, message="OK", data=data)
        except AppException as exc:
            return ActionResult(
                ok=False,
                error_code=exc.error_code,
                message=exc.message,
                data={},
            )

    def create_schedule(
        self,
        user_id: int,
        device_id: int,
        command: str,
        trigger_time: datetime,
    ) -> ActionResult:
        trigger_vn = ensure_vn_tz(trigger_time)
        if trigger_vn <= now_vn():
            return ActionResult(
                ok=False,
                error_code="VALIDATION_ERROR",
                message="Thời điểm hẹn giờ phải lớn hơn thời điểm hiện tại.",
            )

        with SessionLocal() as db:
            dev = db.get(Device, device_id)
            if dev is None:
                return ActionResult(
                    ok=False,
                    error_code="NOT_FOUND",
                    message=f"Không tìm thấy thiết bị id={device_id}.",
                )
            sched = Schedule(
                user_id=user_id,
                device_id=device_id,
                command=command.strip().upper(),
                trigger_time=trigger_vn,
                status="pending",
                created_at=now_vn(),
            )
            db.add(sched)
            db.commit()
            db.refresh(sched)

            payload = {
                "schedule_id": sched.id,
                "device_id": sched.device_id,
                "device_name": dev.name,
                "command": sched.command,
                "trigger_time": trigger_vn.isoformat(),
            }

        socket_manager.emit_from_thread(
            "schedule_updated",
            {
                "action": "created",
                "schedule_id": payload["schedule_id"],
                "device_id": payload["device_id"],
                "command": payload["command"],
                "trigger_time": payload["trigger_time"],
            },
        )
        return ActionResult(ok=True, message="Đã tạo hẹn giờ.", data=payload)

    def list_schedules(self, user_id: Optional[int] = None) -> List[ScheduleSnapshot]:
        with SessionLocal() as db:
            stmt = (
                select(Schedule)
                .options(joinedload(Schedule.device))
                .where(Schedule.status == "pending")
                .order_by(Schedule.trigger_time.asc())
            )
            if user_id is not None:
                stmt = stmt.where(Schedule.user_id == user_id)
            rows = db.scalars(stmt).all()
            return [
                ScheduleSnapshot(
                    id=s.id,
                    device_id=s.device_id,
                    device_name=s.device.name if s.device else "",
                    command=s.command,
                    trigger_time_iso=s.trigger_time.isoformat(),
                    status=s.status,
                )
                for s in rows
            ]

    def create_alarm(
        self,
        user_id: int,
        time_hhmm: str,
        label: str,
        repeat_mode: str = "once",
    ) -> ActionResult:
        norm_repeat = repeat_mode.strip().lower()
        if norm_repeat not in ("once", "daily", "weekdays"):
            return ActionResult(
                ok=False,
                error_code="VALIDATION_ERROR",
                message="Chế độ lặp báo thức phải thuộc once, daily hoặc weekdays.",
            )

        alarm_id = f"alarm_{uuid.uuid4().hex[:8]}"
        with SessionLocal() as db:
            alarm = Alarm(
                id=alarm_id,
                user_id=user_id,
                label=label.strip() or "Báo thức",
                time=time_hhmm.strip(),
                repeat_mode=norm_repeat,
                enabled=True,
                created_at=now_vn(),
            )
            db.add(alarm)
            db.commit()

        return ActionResult(
            ok=True,
            message="Đã đặt báo thức.",
            data={
                "alarm_id": alarm_id,
                "time": time_hhmm.strip(),
                "label": label.strip() or "Báo thức",
                "repeat_mode": norm_repeat,
            },
        )

    def list_alarms(self, user_id: Optional[int] = None) -> List[AlarmSnapshot]:
        with SessionLocal() as db:
            stmt = select(Alarm).where(Alarm.enabled == True).order_by(Alarm.time.asc())  # noqa: E712
            if user_id is not None:
                stmt = stmt.where((Alarm.user_id == user_id) | (Alarm.user_id.is_(None)))
            rows = db.scalars(stmt).all()
            return [
                AlarmSnapshot(
                    id=a.id,
                    label=a.label,
                    time=a.time,
                    repeat_mode=a.repeat_mode,
                    enabled=a.enabled,
                )
                for a in rows
            ]

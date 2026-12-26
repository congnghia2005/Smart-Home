"""3 Background Workers chạy trong tiến trình duy nhất (--workers 1):
1. schedule_worker (5s): thực thi lịch hẹn giờ đến hạn.
2. buzzer_alarm_worker (15s): hỗ trợ once | daily | weekdays, chốt last_triggered_date = today_vn,
   chỉ bật Loa Báo Thức (id=12) + Đèn Phòng Ngủ (id=2) và tự động tắt sau 60s.
3. cleanup_worker (24h): dọn gợi ý hết hạn và lịch sử cảm biến quá 30 ngày.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
import threading
from typing import Dict, List, Optional, Tuple

from sqlalchemy import delete, select

from backend.core.database import SessionLocal
from backend.core.responses import AppException
from backend.core.socket_manager import socket_manager
from backend.core.timezone import ensure_vn_tz, now_vn
from backend.models.db_models import Alarm, DeviceHistory, PendingSuggestion, Schedule
from backend.services.mqtt_service import MQTTService, mqtt_service

logger = logging.getLogger(__name__)

SCHEDULE_INTERVAL_SEC = 5.0
ALARM_INTERVAL_SEC = 15.0
CLEANUP_INTERVAL_SEC = 86400.0
ALARM_AUTO_OFF_SEC = 60.0
SCHEDULE_OVERDUE_GRACE_SEC = 60.0


def parse_schedule_command(command_str: str) -> Dict[str, Optional[str | int]]:
    """Chuyển chuỗi command trong bảng schedules thành tham số điều khiển chuẩn."""
    cmd = command_str.strip().upper()
    if cmd in ("ON", "OFF"):
        return {"state": cmd, "speed": None, "action": None}
    if cmd in ("LOCK", "UNLOCK"):
        return {"state": None, "speed": None, "action": cmd}
    if cmd.startswith("SPEED:"):
        speed_val = int(cmd.split(":", 1)[1])
        return {"state": None, "speed": speed_val, "action": None}
    if cmd in ("0", "1", "2", "3"):
        return {"state": None, "speed": int(cmd), "action": None}
    raise ValueError(f"Lệnh hẹn giờ không hỗ trợ: {command_str}")


def run_schedule_tick_once(
    mqtt_svc: MQTTService = mqtt_service,
    now_override: Optional[datetime] = None,
) -> int:
    """Thực thi 1 chu kỳ quét bảng schedules; trả về số lịch đã thực thi thành công."""
    current_dt = ensure_vn_tz(now_override) if now_override is not None else now_vn()
    due_items: List[Tuple[int, int, str, datetime]] = []

    with SessionLocal() as db:
        rows = db.scalars(
            select(Schedule)
            .where(Schedule.status == "pending", Schedule.trigger_time <= current_dt)
            .order_by(Schedule.trigger_time.asc())
        ).all()
        for row in rows:
            due_items.append((row.id, row.device_id, row.command, ensure_vn_tz(row.trigger_time)))

    executed_count = 0
    for sched_id, device_id, command_str, trigger_dt in due_items:
        overdue_sec = (current_dt - trigger_dt).total_seconds()
        try:
            cmd_kwargs = parse_schedule_command(command_str)
            mqtt_svc.send_device_command(
                device_id=device_id,
                state=cmd_kwargs["state"],  # type: ignore[arg-type]
                speed=cmd_kwargs["speed"],  # type: ignore[arg-type]
                action=cmd_kwargs["action"],  # type: ignore[arg-type]
            )
            with SessionLocal() as db:
                sched = db.get(Schedule, sched_id)
                if sched is not None and sched.status == "pending":
                    sched.status = "executed"
                    sched.executed_at = now_vn()
                    db.commit()

            socket_manager.emit_from_thread(
                "schedule_updated",
                {
                    "action": "executed",
                    "schedule_id": sched_id,
                    "device_id": device_id,
                    "command": command_str,
                    "trigger_time": trigger_dt.isoformat(),
                },
            )
            executed_count += 1
        except (AppException, ValueError) as exc:
            logger.warning("Chưa thể thực thi schedule id=%s: %s", sched_id, exc)
            if isinstance(exc, ValueError) or overdue_sec > SCHEDULE_OVERDUE_GRACE_SEC:
                with SessionLocal() as db:
                    sched = db.get(Schedule, sched_id)
                    if sched is not None and sched.status == "pending":
                        sched.status = "failed"
                        db.commit()

    return executed_count


def run_alarm_tick_once(
    mqtt_svc: MQTTService = mqtt_service,
    stop_event: Optional[threading.Event] = None,
    auto_off_sec: float = ALARM_AUTO_OFF_SEC,
    now_override: Optional[datetime] = None,
) -> List[str]:
    """Thực thi 1 chu kỳ kiểm tra báo thức; trả về danh sách alarm_id vừa kích hoạt."""
    current_dt = ensure_vn_tz(now_override) if now_override is not None else now_vn()
    today_date = current_dt.date()
    current_hhmm = current_dt.strftime("%H:%M")
    is_weekday = current_dt.weekday() < 5  # Thứ 2 (0) -> Thứ 6 (4)

    triggered_alarms: List[Tuple[str, str, str]] = []

    with SessionLocal() as db:
        candidates = db.scalars(
            select(Alarm).where(
                Alarm.enabled == True,  # noqa: E712 (SQL Server BIT yêu cầu '= 1', không hỗ trợ 'IS 1')
                Alarm.time == current_hhmm,
            )
        ).all()

        for alarm in candidates:
            if alarm.last_triggered_date == today_date:
                continue

            if alarm.repeat_mode == "weekdays" and not is_weekday:
                continue

            # Chốt last_triggered_date ngay trước khi phát lệnh để chống kích hoạt lặp trong ngày
            alarm.last_triggered_date = today_date
            if alarm.repeat_mode == "once":
                alarm.enabled = False

            triggered_alarms.append((alarm.id, alarm.label, alarm.time))

        if triggered_alarms:
            db.commit()

    triggered_ids: List[str] = []
    for alarm_id, label, time_str in triggered_alarms:
        triggered_ids.append(alarm_id)
        socket_manager.emit_from_thread(
            "alarm_triggered",
            {
                "alarm_id": alarm_id,
                "label": label,
                "time": time_str,
            },
        )
        logger.info("Báo thức kích hoạt: id=%s label='%s' time=%s", alarm_id, label, time_str)

        # Chỉ bật Loa Báo Thức (id=12) và Đèn Phòng Ngủ (id=2) theo đúng docs/CONTRACT.md
        for target_dev_id in (12, 2):
            try:
                mqtt_svc.send_device_command(device_id=target_dev_id, state="ON")
            except AppException as exc:
                logger.warning(
                    "Báo thức %s không bật được thiết bị id=%s: %s",
                    alarm_id,
                    target_dev_id,
                    exc.message,
                )

        if auto_off_sec > 0:
            off_thread = threading.Thread(
                target=_auto_turn_off_alarm_devices,
                args=(mqtt_svc, stop_event, auto_off_sec, alarm_id),
                daemon=True,
                name=f"alarm-off-{alarm_id}",
            )
            off_thread.start()

    return triggered_ids


def _auto_turn_off_alarm_devices(
    mqtt_svc: MQTTService,
    stop_event: Optional[threading.Event],
    delay_sec: float,
    alarm_id: str,
) -> None:
    """Đợi đủ 60s rồi gửi lệnh tắt Loa Báo Thức (id=12) và Đèn Phòng Ngủ (id=2)."""
    if stop_event is not None:
        if stop_event.wait(timeout=delay_sec):
            return
    else:
        threading.Event().wait(timeout=delay_sec)

    for target_dev_id in (12, 2):
        try:
            mqtt_svc.send_device_command(device_id=target_dev_id, state="OFF")
        except AppException as exc:
            logger.warning(
                "Tự động tắt báo thức %s thiết bị id=%s thất bại: %s",
                alarm_id,
                target_dev_id,
                exc.message,
            )


def run_cleanup_tick_once(now_override: Optional[datetime] = None) -> Dict[str, int]:
    """Đánh dấu hết hạn pending_suggestions quá hạn và dọn lịch sử cảm biến > 30 ngày."""
    current_dt = ensure_vn_tz(now_override) if now_override is not None else now_vn()
    history_cutoff = current_dt - timedelta(days=30)
    suggestion_delete_cutoff = current_dt - timedelta(days=7)

    with SessionLocal() as db:
        expired_rows = db.scalars(
            select(PendingSuggestion).where(
                PendingSuggestion.status == "pending",
                PendingSuggestion.expires_at <= current_dt,
            )
        ).all()
        for item in expired_rows:
            item.status = "expired"
        expired_marked = len(expired_rows)

        del_sugg_res = db.execute(
            delete(PendingSuggestion).where(PendingSuggestion.expires_at < suggestion_delete_cutoff)
        )
        del_hist_res = db.execute(
            delete(DeviceHistory).where(DeviceHistory.timestamp < history_cutoff)
        )
        db.commit()

    return {
        "expired_marked": expired_marked,
        "suggestions_deleted": del_sugg_res.rowcount or 0,
        "history_deleted": del_hist_res.rowcount or 0,
    }


class BackgroundWorkerManager:
    """Quản lý vòng đời của 3 luồng nền trong FastAPI lifespan."""

    def __init__(self, mqtt_svc: MQTTService = mqtt_service) -> None:
        self._mqtt_svc = mqtt_svc
        self._stop_event = threading.Event()
        self._threads: List[threading.Thread] = []

    def start(self) -> None:
        if any(t.is_alive() for t in self._threads):
            return

        self._stop_event.clear()
        specs = [
            ("schedule_worker", self._schedule_loop),
            ("buzzer_alarm_worker", self._alarm_loop),
            ("cleanup_worker", self._cleanup_loop),
        ]
        self._threads = []
        for name, target in specs:
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self, join_timeout: float = 3.0) -> None:
        self._stop_event.set()
        for thread in self._threads:
            if thread.is_alive():
                thread.join(timeout=join_timeout)
        self._threads.clear()

    def _schedule_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                run_schedule_tick_once(self._mqtt_svc)
            except Exception as exc:
                logger.exception("Lỗi trong schedule_worker: %s", exc)
            self._stop_event.wait(timeout=SCHEDULE_INTERVAL_SEC)

    def _alarm_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                run_alarm_tick_once(self._mqtt_svc, stop_event=self._stop_event)
            except Exception as exc:
                logger.exception("Lỗi trong buzzer_alarm_worker: %s", exc)
            self._stop_event.wait(timeout=ALARM_INTERVAL_SEC)

    def _cleanup_loop(self) -> None:
        # Đợi 10 giây sau khi khởi động rồi chạy dọn dẹp lần đầu, sau đó mỗi 24h
        if self._stop_event.wait(timeout=10.0):
            return
        while not self._stop_event.is_set():
            try:
                stats = run_cleanup_tick_once()
                logger.info("cleanup_worker hoàn tất: %s", stats)
            except Exception as exc:
                logger.exception("Lỗi trong cleanup_worker: %s", exc)
            self._stop_event.wait(timeout=CLEANUP_INTERVAL_SEC)


worker_manager = BackgroundWorkerManager(mqtt_service)

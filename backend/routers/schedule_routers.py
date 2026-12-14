"""Router 7: Hẹn giờ Điều khiển Thiết bị (/api/schedules)."""

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from backend.core.database import get_db
from backend.core.responses import AppException, ok_response
from backend.core.security import get_current_user
from backend.core.socket_manager import socket_manager
from backend.core.timezone import ensure_vn_tz, now_vn
from backend.models.db_models import Device, Schedule, User
from backend.schemas.api_schemas import ScheduleCreateRequest
from backend.services.mqtt_service import mqtt_service
from backend.workers.worker import parse_schedule_command

router = APIRouter(prefix="/api/schedules", tags=["7. Schedules"])


def _serialize_schedule(sched: Schedule) -> dict:
    return {
        "id": sched.id,
        "user_id": sched.user_id,
        "device_id": sched.device_id,
        "device_name": sched.device.name if sched.device else "",
        "command": sched.command,
        "trigger_time": sched.trigger_time.isoformat() if sched.trigger_time else "",
        "status": sched.status,
        "created_at": sched.created_at.isoformat() if sched.created_at else "",
        "executed_at": sched.executed_at.isoformat() if sched.executed_at else None,
    }


@router.get("")
def list_schedules(
    status: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Lấy danh sách lịch hẹn giờ (mặc định trả tất cả của người dùng hoặc toàn nhà nếu là admin)."""
    stmt = select(Schedule).options(joinedload(Schedule.device)).order_by(Schedule.trigger_time.desc())
    if current_user.role != "admin":
        stmt = stmt.where((Schedule.user_id == current_user.id) | (Schedule.user_id.is_(None)))
    if status:
        stmt = stmt.where(Schedule.status == status.strip().lower())

    rows = db.scalars(stmt).all()
    return ok_response(
        data={"schedules": [_serialize_schedule(s) for s in rows]},
        message="OK",
    )


@router.post("")
def create_schedule(
    payload: ScheduleCreateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Tạo lịch hẹn giờ mới theo DATETIME2 Asia/Ho_Chi_Minh và phát sự kiện schedule_updated."""
    dev = db.get(Device, payload.device_id)
    if dev is None:
        raise AppException(404, "NOT_FOUND", f"Không tìm thấy thiết bị id={payload.device_id}.")

    # Kiểm chứng command tương thích với loại thiết bị
    parsed_cmd = parse_schedule_command(payload.command)
    mqtt_service.build_device_mqtt_payload(
        dev_type=dev.type,
        req_id="validate",
        state=parsed_cmd["state"],  # type: ignore[arg-type]
        speed=parsed_cmd["speed"],  # type: ignore[arg-type]
        action=parsed_cmd["action"],  # type: ignore[arg-type]
    )

    trigger_vn = ensure_vn_tz(payload.trigger_time)
    if trigger_vn <= now_vn():
        raise AppException(
            400,
            "VALIDATION_ERROR",
            "Thời điểm hẹn giờ (trigger_time) phải nằm ở tương lai.",
        )

    sched = Schedule(
        user_id=current_user.id,
        device_id=dev.id,
        command=payload.command,
        trigger_time=trigger_vn,
        status="pending",
        created_at=now_vn(),
    )
    db.add(sched)
    db.commit()
    db.refresh(sched)
    sched.device = dev

    socket_manager.emit_from_thread(
        "schedule_updated",
        {
            "action": "created",
            "schedule_id": sched.id,
            "device_id": sched.device_id,
            "command": sched.command,
            "trigger_time": trigger_vn.isoformat(),
        },
    )

    return ok_response(
        data={"schedule": _serialize_schedule(sched)},
        message="Đã tạo lịch hẹn giờ thành công.",
        status_code=201,
    )


@router.delete("/{schedule_id}")
def cancel_schedule(
    schedule_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Hủy lịch hẹn giờ đang chờ thực thi."""
    sched = db.scalar(
        select(Schedule).options(joinedload(Schedule.device)).where(Schedule.id == schedule_id)
    )
    if sched is None:
        raise AppException(404, "NOT_FOUND", f"Không tìm thấy lịch hẹn giờ id={schedule_id}.")

    if current_user.role != "admin" and sched.user_id not in (None, current_user.id):
        raise AppException(403, "FORBIDDEN", "Bạn không có quyền hủy lịch hẹn giờ này.")

    sched.status = "cancelled"
    db.commit()

    socket_manager.emit_from_thread(
        "schedule_updated",
        {
            "action": "cancelled",
            "schedule_id": sched.id,
            "device_id": sched.device_id,
            "command": sched.command,
            "trigger_time": sched.trigger_time.isoformat() if sched.trigger_time else "",
        },
    )

    return ok_response(
        data={"schedule": _serialize_schedule(sched)},
        message="Đã hủy lịch hẹn giờ.",
    )

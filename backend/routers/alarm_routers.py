"""Router 8: Báo thức (/api/alarms) — repeat_mode thuộc once | daily | weekdays."""

import uuid

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.core.responses import AppException, ok_response
from backend.core.security import get_current_user
from backend.core.timezone import now_vn
from backend.models.db_models import Alarm, User
from backend.schemas.api_schemas import AlarmCreateRequest, AlarmUpdateRequest

router = APIRouter(prefix="/api/alarms", tags=["8. Alarms"])


def _serialize_alarm(alarm: Alarm) -> dict:
    return {
        "id": alarm.id,
        "alarm_id": alarm.id,
        "user_id": alarm.user_id,
        "label": alarm.label,
        "time": alarm.time,
        "repeat_mode": alarm.repeat_mode,
        "enabled": alarm.enabled,
        "last_triggered_date": alarm.last_triggered_date.isoformat() if alarm.last_triggered_date else None,
        "created_at": alarm.created_at.isoformat() if alarm.created_at else "",
    }


@router.get("")
def list_alarms(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Lấy danh sách báo thức."""
    stmt = select(Alarm).order_by(Alarm.time.asc())
    if current_user.role != "admin":
        stmt = stmt.where((Alarm.user_id == current_user.id) | (Alarm.user_id.is_(None)))

    rows = db.scalars(stmt).all()
    return ok_response(
        data={"alarms": [_serialize_alarm(a) for a in rows]},
        message="OK",
    )


@router.post("")
def create_alarm(
    payload: AlarmCreateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Tạo báo thức mới (kích hoạt Loa Báo Thức id=12 + Đèn Phòng Ngủ id=2 trong 60s)."""
    alarm_id = f"alarm_{uuid.uuid4().hex[:8]}"
    alarm = Alarm(
        id=alarm_id,
        user_id=current_user.id,
        label=payload.label.strip(),
        time=payload.time,
        repeat_mode=payload.repeat_mode,
        enabled=payload.enabled,
        last_triggered_date=None,
        created_at=now_vn(),
    )
    db.add(alarm)
    db.commit()
    db.refresh(alarm)

    return ok_response(
        data={"alarm": _serialize_alarm(alarm)},
        message="Đã tạo báo thức thành công.",
        status_code=201,
    )


@router.patch("/{alarm_id}")
def update_alarm(
    alarm_id: str,
    payload: AlarmUpdateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Cập nhật giờ, nhãn, repeat_mode hoặc trạng thái bật/tắt của báo thức."""
    alarm = db.get(Alarm, alarm_id)
    if alarm is None:
        raise AppException(404, "NOT_FOUND", f"Không tìm thấy báo thức id='{alarm_id}'.")

    if current_user.role != "admin" and alarm.user_id not in (None, current_user.id):
        raise AppException(403, "FORBIDDEN", "Bạn không có quyền chỉnh sửa báo thức này.")

    if payload.time is not None and payload.time != alarm.time:
        alarm.time = payload.time
        alarm.last_triggered_date = None
    if payload.label is not None:
        alarm.label = payload.label.strip()
    if payload.repeat_mode is not None:
        alarm.repeat_mode = payload.repeat_mode
    if payload.enabled is not None:
        alarm.enabled = payload.enabled

    db.commit()
    db.refresh(alarm)
    return ok_response(
        data={"alarm": _serialize_alarm(alarm)},
        message="Đã cập nhật báo thức.",
    )


@router.delete("/{alarm_id}")
def delete_alarm(
    alarm_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Xóa hoàn toàn báo thức."""
    alarm = db.get(Alarm, alarm_id)
    if alarm is None:
        raise AppException(404, "NOT_FOUND", f"Không tìm thấy báo thức id='{alarm_id}'.")

    if current_user.role != "admin" and alarm.user_id not in (None, current_user.id):
        raise AppException(403, "FORBIDDEN", "Bạn không có quyền xóa báo thức này.")

    db.delete(alarm)
    db.commit()
    return ok_response(
        data={"deleted_id": alarm_id},
        message="Đã xóa báo thức.",
    )

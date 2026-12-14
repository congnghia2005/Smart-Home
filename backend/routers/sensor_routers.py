"""Router 6: Cảm biến Nhiệt ẩm & Ánh sáng (/api/sensors) — đọc mới nhất & lịch sử vẽ biểu đồ."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy import desc, select
from sqlalchemy.orm import Session, joinedload

from backend.core.database import get_db
from backend.core.responses import AppException, ok_response
from backend.core.security import get_current_user
from backend.models.db_models import Device, DeviceHistory, User

router = APIRouter(prefix="/api/sensors", tags=["6. Sensors"])


@router.get("/latest")
def get_latest_sensors(
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    """Lấy giá trị mới nhất của Cảm biến Nhiệt ẩm (id=9) và Cảm biến Ánh sáng (id=10)."""
    sensors_out = []
    for sensor_id in (9, 10):
        dev = db.scalar(
            select(Device).options(joinedload(Device.room)).where(Device.id == sensor_id)
        )
        if dev is None:
            continue

        latest = db.scalar(
            select(DeviceHistory)
            .where(DeviceHistory.device_id == sensor_id)
            .order_by(desc(DeviceHistory.timestamp))
            .limit(1)
        )
        sensors_out.append(
            {
                "device_id": dev.id,
                "name": dev.name,
                "room_id": dev.room_id,
                "room_name": dev.room.name if dev.room else "",
                "type": dev.type,
                "value1": latest.value1 if latest else None,
                "value2": latest.value2 if latest else None,
                "unit1": latest.unit1 if latest else ("°C" if sensor_id == 9 else "%"),
                "unit2": latest.unit2 if latest else ("%" if sensor_id == 9 else "adc"),
                "timestamp": latest.timestamp.isoformat() if latest and latest.timestamp else None,
            }
        )

    return ok_response(data={"sensors": sensors_out}, message="OK")


@router.get("/history/{device_id}")
def get_sensor_history(
    device_id: int,
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    """Lấy lịch sử device_history theo thứ tự thời gian tăng dần để vẽ MPAndroidChart."""
    dev = db.get(Device, device_id)
    if dev is None:
        raise AppException(404, "NOT_FOUND", f"Không tìm thấy thiết bị id={device_id}.")

    rows = db.scalars(
        select(DeviceHistory)
        .where(DeviceHistory.device_id == device_id)
        .order_by(desc(DeviceHistory.timestamp))
        .limit(limit)
    ).all()

    # Đảo lại theo chiều thời gian cũ -> mới cho trục X của biểu đồ
    chronological = list(reversed(rows))
    history_data = [
        {
            "id": r.id,
            "device_id": r.device_id,
            "value1": r.value1,
            "value2": r.value2,
            "unit1": r.unit1,
            "unit2": r.unit2,
            "status_text": r.status_text,
            "source": r.source,
            "timestamp": r.timestamp.isoformat() if r.timestamp else "",
        }
        for r in chronological
    ]
    return ok_response(
        data={
            "device_id": dev.id,
            "device_name": dev.name,
            "type": dev.type,
            "count": len(history_data),
            "history": history_data,
        },
        message="OK",
    )

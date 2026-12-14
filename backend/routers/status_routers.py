"""Router 3: Trạng thái Phòng & Thiết bị (/api/status) — khớp 100% docs/CONTRACT.md."""

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from backend.core.database import get_db
from backend.core.responses import AppException, ok_response
from backend.core.security import get_current_user
from backend.models.db_models import Device, Room, User
from backend.services.mqtt_service import mqtt_service

router = APIRouter(prefix="/api/status", tags=["3. Status"])


def serialize_device(dev: Device) -> dict:
    return {
        "id": dev.id,
        "name": dev.name,
        "room_id": dev.room_id,
        "room_name": dev.room.name if dev.room else "",
        "room_slug": dev.room.slug if dev.room else "",
        "type": dev.type,
        "gpio_pin": dev.gpio_pin,
        "status": dev.status,
        "speed": dev.speed,
        "source": dev.last_source,
        "updated_at": dev.updated_at.isoformat() if dev.updated_at else "",
    }


@router.get("/rooms")
def list_rooms(
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    """Lấy danh sách 4 phòng chuẩn."""
    rooms = db.scalars(
        select(Room).options(joinedload(Room.devices)).order_by(Room.id.asc())
    ).unique().all()

    data = [
        {
            "id": r.id,
            "name": r.name,
            "slug": r.slug,
            "device_count": len(r.devices),
        }
        for r in rooms
    ]
    return ok_response(data={"rooms": data}, message="OK")


@router.get("/devices")
def list_devices(
    room_id: Optional[int] = Query(default=None, ge=1, le=4),
    device_type: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    """Trả về mảng devices kèm auto_modes: {'light': bool, 'fan': bool} và esp32_online: bool."""
    stmt = select(Device).options(joinedload(Device.room)).order_by(Device.id.asc())
    if room_id is not None:
        stmt = stmt.where(Device.room_id == room_id)
    if device_type is not None:
        stmt = stmt.where(Device.type == device_type.strip().lower())

    devices = db.scalars(stmt).all()
    return ok_response(
        data={
            "devices": [serialize_device(d) for d in devices],
            "auto_modes": mqtt_service.get_auto_modes(),
            "esp32_online": mqtt_service.esp32_online,
        },
        message="OK",
    )


@router.get("/devices/{device_id}")
def get_device_detail(
    device_id: int,
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    """Lấy chi tiết 1 thiết bị theo id."""
    dev = db.scalar(
        select(Device).options(joinedload(Device.room)).where(Device.id == device_id)
    )
    if dev is None:
        raise AppException(404, "NOT_FOUND", f"Không tìm thấy thiết bị id={device_id}.")
    return ok_response(
        data={
            "device": serialize_device(dev),
            "esp32_online": mqtt_service.esp32_online,
        },
        message="OK",
    )

"""Router 5: Điều khiển Hàng loạt (/api/bulk) — đồng bộ ACK từng thiết bị trên SQL Server."""

from typing import Dict, List

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.core.responses import AppException, ok_response
from backend.core.security import get_current_user
from backend.models.db_models import Device, User
from backend.schemas.api_schemas import BulkCommandItem, BulkControlRequest
from backend.services.mqtt_service import mqtt_service

router = APIRouter(prefix="/api/bulk", tags=["5. Bulk Control"])

CONTROLLABLE_TYPES = ("light", "fan", "door_lock", "buzzer")


@router.post("/control")
def bulk_control_devices(
    payload: BulkControlRequest,
    db: Session = Depends(get_db),
    _current_user: User = Depends(get_current_user),
):
    """Điều khiển nhiều thiết bị cùng lúc (theo danh sách commands hoặc lọc theo room_id / device_type)."""
    if not mqtt_service.is_esp32_ready():
        raise AppException(
            503,
            "ESP32_OFFLINE",
            "ESP32 hiện đang ngoại tuyến (offline), không thể thực hiện điều khiển hàng loạt.",
        )

    commands_to_run: List[BulkCommandItem] = []

    if payload.commands:
        commands_to_run.extend(payload.commands)
    else:
        if payload.device_type is None and payload.room_id is None:
            raise AppException(
                400,
                "VALIDATION_ERROR",
                "Vui lòng truyền danh sách 'commands' hoặc tiêu chí lọc ('device_type' / 'room_id').",
            )
        stmt = select(Device).where(Device.type.in_(CONTROLLABLE_TYPES)).order_by(Device.id.asc())
        if payload.room_id is not None:
            stmt = stmt.where(Device.room_id == payload.room_id)
        if payload.device_type is not None:
            stmt = stmt.where(Device.type == payload.device_type)

        matched_devices = db.scalars(stmt).all()
        if not matched_devices:
            raise AppException(
                404,
                "NOT_FOUND",
                "Không có thiết bị điều khiển nào khớp với bộ lọc đã chọn.",
            )

        for dev in matched_devices:
            commands_to_run.append(
                BulkCommandItem(
                    device_id=dev.id,
                    state=payload.state,
                    speed=payload.speed,
                    action=payload.action,
                )
            )

    results: List[Dict] = []
    for item in commands_to_run:
        ack_data = mqtt_service.send_device_command(
            device_id=item.device_id,
            state=item.state,
            speed=item.speed,
            action=item.action,
        )
        results.append(ack_data)

    return ok_response(
        data={
            "total": len(results),
            "results": results,
            "auto_modes": mqtt_service.get_auto_modes(),
        },
        message=f"Đã điều khiển thành công {len(results)} thiết bị.",
    )

"""Router 4: Điều khiển Đơn lẻ & Auto Mode (/api/control) — chờ MQTT ACK tối đa 3.0s."""

from fastapi import APIRouter, Depends

from backend.core.responses import ok_response
from backend.core.security import get_current_user
from backend.models.db_models import User
from backend.schemas.api_schemas import AutoControlRequest, DeviceControlRequest
from backend.services.mqtt_service import mqtt_service

router = APIRouter(prefix="/api/control", tags=["4. Control"])


@router.post("/device/{device_id}")
def control_single_device(
    device_id: int,
    payload: DeviceControlRequest,
    _current_user: User = Depends(get_current_user),
):
    """Gửi lệnh điều khiển thiết bị, đợi threading.Event ACK tối đa ACK_TIMEOUT_SEC (3.0s).
    - 503 ESP32_OFFLINE nếu ESP32 mất kết nối (không publish).
    - 504 ESP32_ACK_TIMEOUT nếu quá 3.0s không có ACK.
    - 200 OK kèm trạng thái đã cập nhật SQL Server nếu nhận ACK kịp thời.
    """
    ack_data = mqtt_service.send_device_command(
        device_id=device_id,
        state=payload.state,
        speed=payload.speed,
        action=payload.action,
    )
    return ok_response(
        data={
            "device": ack_data,
            "auto_modes": mqtt_service.get_auto_modes(),
        },
        message=f"Đã điều khiển thành công {ack_data['name']}.",
    )


@router.post("/auto/{auto_type}")
def control_auto_mode(
    auto_type: str,
    payload: AutoControlRequest,
    _current_user: User = Depends(get_current_user),
):
    """Bật/tắt chế độ tự động (light | fan | all) kèm chờ ACK từ ESP32."""
    result = mqtt_service.send_auto_command(
        auto_type=auto_type,
        enabled=payload.enabled,
    )
    return ok_response(
        data=result,
        message=f"Đã cập nhật chế độ tự động '{result['requested_type']}'.",
    )

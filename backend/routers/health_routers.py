"""Router 1: Health Check (/api/health) — kiểm tra SQL Server, Mosquitto và trạng thái ESP32."""

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.core.database import get_db
from backend.core.responses import AppException, ok_response
from backend.core.timezone import now_vn
from backend.services.mqtt_service import mqtt_service

router = APIRouter(prefix="/api/health", tags=["1. Health"])


@router.get("")
def get_health(db: Session = Depends(get_db)):
    """Endpoint đồng bộ (def) kiểm tra sức khỏe kết nối SQL Server, MQTT và ESP32."""
    try:
        db.execute(text("SELECT 1")).scalar_one()
        db_ok = True
    except SQLAlchemyError as exc:
        raise AppException(
            503,
            "INTERNAL_ERROR",
            f"Không thể kết nối tới Microsoft SQL Server: {exc.__class__.__name__}",
        ) from exc

    cfg = get_settings()
    return ok_response(
        data={
            "service": "SmartHome Vietnamese Voice IoT Backend",
            "environment": cfg.APP_ENV,
            "database": "Microsoft SQL Server",
            "db_connected": db_ok,
            "mqtt_connected": mqtt_service.mqtt_connected,
            "esp32_online": mqtt_service.esp32_online,
            "auto_modes": mqtt_service.get_auto_modes(),
            "timestamp": now_vn().isoformat(),
        },
        message="Hệ thống hoạt động bình thường.",
    )

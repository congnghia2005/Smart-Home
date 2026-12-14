"""Router 11: Thời tiết (/api/weather) — luôn an toàn với is_offline_fallback=True khi mất Internet."""

from fastapi import APIRouter, Depends, Query

from backend.core.responses import ok_response
from backend.core.security import get_current_user
from backend.models.db_models import User
from backend.services.weather_service import weather_service

router = APIRouter(prefix="/api/weather", tags=["11. Weather"])


@router.get("/current")
def get_current_weather(
    refresh: bool = Query(default=False),
    _current_user: User = Depends(get_current_user),
):
    """Trả về thông tin thời tiết hiện tại (không bao giờ crash 500 khi phòng bảo vệ mất Internet)."""
    weather_data = weather_service.get_current_weather(force_refresh=refresh)
    return ok_response(data=weather_data, message="OK")

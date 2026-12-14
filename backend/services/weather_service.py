"""Dịch vụ Thời tiết có bộ nhớ đệm và Offline Fallback an toàn (không bao giờ crash 500 khi mất mạng)."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, Optional

import httpx
from sqlalchemy import desc, select

from backend.core.config import get_settings
from backend.core.database import SessionLocal
from backend.core.timezone import now_vn
from backend.models.db_models import DeviceHistory

logger = logging.getLogger(__name__)

WMO_WEATHER_DESCRIPTIONS: Dict[int, str] = {
    0: "Trời quang đãng",
    1: "Ít mây",
    2: "Có mây rải rác",
    3: "Nhiều mây",
    45: "Có sương mù",
    48: "Sương mù dày",
    51: "Mưa phùn nhẹ",
    53: "Mưa phùn vừa",
    55: "Mưa phùn dày",
    61: "Mưa nhỏ",
    63: "Mưa vừa",
    65: "Mưa to",
    80: "Mưa rào nhẹ",
    81: "Mưa rào vừa",
    82: "Mưa rào lớn",
    95: "Có dông",
}


class WeatherService:
    """Lấy thời tiết bên ngoài kết hợp nhiệt ẩm trong nhà, tự chuyển sang offline fallback khi mất Internet."""

    def __init__(self, cache_ttl_sec: float = 600.0) -> None:
        self._lock = threading.Lock()
        self._cache_ttl_sec = cache_ttl_sec
        self._cached_outdoor: Optional[Dict[str, Any]] = None
        self._cached_at_monotonic: float = 0.0

    def _get_latest_indoor_dht11(self) -> Dict[str, Optional[float]]:
        with SessionLocal() as db:
            latest = db.scalar(
                select(DeviceHistory)
                .where(DeviceHistory.device_id == 9)
                .order_by(desc(DeviceHistory.timestamp))
                .limit(1)
            )
            if latest is None:
                return {"indoor_temp": None, "indoor_humi": None}
            return {
                "indoor_temp": latest.value1,
                "indoor_humi": latest.value2,
            }

    def get_current_weather(self, force_refresh: bool = False) -> Dict[str, Any]:
        cfg = get_settings()
        indoor = self._get_latest_indoor_dht11()
        now_mono = time.monotonic()

        with self._lock:
            if (
                not force_refresh
                and self._cached_outdoor is not None
                and (now_mono - self._cached_at_monotonic) < self._cache_ttl_sec
            ):
                result = dict(self._cached_outdoor)
                result.update(indoor)
                result["is_offline_fallback"] = False
                return result

        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": cfg.WEATHER_LAT,
            "longitude": cfg.WEATHER_LON,
            "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
            "timezone": "Asia/Ho_Chi_Minh",
        }

        try:
            with httpx.Client(timeout=2.5) as client:
                response = client.get(url, params=params)
                response.raise_for_status()
                body = response.json()

            current = body["current"]
            code = int(current.get("weather_code", 0))
            outdoor_data: Dict[str, Any] = {
                "city": cfg.WEATHER_CITY,
                "outdoor_temp": round(float(current["temperature_2m"]), 1),
                "outdoor_humi": round(float(current["relative_humidity_2m"]), 1),
                "wind_speed_kmh": round(float(current.get("wind_speed_10m", 0.0)), 1),
                "weather_code": code,
                "description": WMO_WEATHER_DESCRIPTIONS.get(code, "Thời tiết ổn định"),
                "updated_at": now_vn().isoformat(),
            }

            with self._lock:
                self._cached_outdoor = dict(outdoor_data)
                self._cached_at_monotonic = now_mono

            outdoor_data.update(indoor)
            outdoor_data["is_offline_fallback"] = False
            return outdoor_data
        except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Không có kết nối Internet tới API thời tiết, dùng dữ liệu fallback an toàn: %s", exc)
            with self._lock:
                cached = dict(self._cached_outdoor) if self._cached_outdoor is not None else None

            if cached is not None:
                cached.update(indoor)
                cached["is_offline_fallback"] = True
                cached["description"] = f"{cached['description']} (bản lưu cục bộ)"
                return cached

            fallback_temp = indoor["indoor_temp"] if indoor["indoor_temp"] is not None else 29.0
            fallback_humi = indoor["indoor_humi"] if indoor["indoor_humi"] is not None else 68.0
            return {
                "city": cfg.WEATHER_CITY,
                "outdoor_temp": fallback_temp,
                "outdoor_humi": fallback_humi,
                "wind_speed_kmh": 0.0,
                "weather_code": 1,
                "description": "Chế độ mạng cục bộ LAN (không có Internet)",
                "updated_at": now_vn().isoformat(),
                "indoor_temp": indoor["indoor_temp"],
                "indoor_humi": indoor["indoor_humi"],
                "is_offline_fallback": True,
            }


weather_service = WeatherService()

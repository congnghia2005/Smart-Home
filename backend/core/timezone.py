"""Tiện ích thời gian chuẩn múi giờ Việt Nam (Asia/Ho_Chi_Minh) cho toàn bộ Backend."""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")


def now_vn() -> datetime:
    """Trả về thời điểm hiện tại có gắn múi giờ Asia/Ho_Chi_Minh."""
    return datetime.now(VN_TZ)


def today_vn() -> date:
    """Trả về ngày hiện tại theo múi giờ Asia/Ho_Chi_Minh."""
    return now_vn().date()


def ensure_vn_tz(dt: datetime) -> datetime:
    """Chuẩn hóa đối tượng datetime sang Asia/Ho_Chi_Minh (gắn tz nếu đang naive)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=VN_TZ)
    return dt.astimezone(VN_TZ)


def to_sql_naive_vn(dt: datetime) -> datetime:
    """Chuyển datetime về giờ địa phương Asia/Ho_Chi_Minh dạng naive để lưu vào cột DATETIME2."""
    return ensure_vn_tz(dt).replace(tzinfo=None)

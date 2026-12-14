"""Pydantic v2 Schemas cho toàn bộ 11 nhóm Routers theo đúng docs/CONTRACT.md."""

from __future__ import annotations

from datetime import datetime
import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

TIME_HHMM_REGEX = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


# =====================================================================
# 1. AUTH SCHEMAS
# =====================================================================
class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(..., min_length=1, max_length=200)
    invite_code: str = Field(..., min_length=1, max_length=100)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=200)


class UserProfileOut(BaseModel):
    id: int
    username: str
    role: str
    is_active: bool
    created_at: str


# =====================================================================
# 2. CONTROL & BULK SCHEMAS
# =====================================================================
class DeviceControlRequest(BaseModel):
    state: Optional[Literal["ON", "OFF", "on", "off"]] = None
    speed: Optional[int] = Field(default=None, ge=0, le=3)
    action: Optional[Literal["LOCK", "UNLOCK", "lock", "unlock"]] = None


class AutoControlRequest(BaseModel):
    enabled: bool


class BulkCommandItem(BaseModel):
    device_id: int = Field(..., ge=1, le=12)
    state: Optional[Literal["ON", "OFF", "on", "off"]] = None
    speed: Optional[int] = Field(default=None, ge=0, le=3)
    action: Optional[Literal["LOCK", "UNLOCK", "lock", "unlock"]] = None


class BulkControlRequest(BaseModel):
    """Hỗ trợ truyền danh sách lệnh cụ thể hoặc điều khiển gom nhóm theo phòng / loại thiết bị."""

    commands: Optional[List[BulkCommandItem]] = None
    room_id: Optional[int] = Field(default=None, ge=1, le=4)
    device_type: Optional[Literal["light", "fan", "door_lock", "buzzer"]] = None
    state: Optional[Literal["ON", "OFF", "on", "off"]] = None
    speed: Optional[int] = Field(default=None, ge=0, le=3)
    action: Optional[Literal["LOCK", "UNLOCK", "lock", "unlock"]] = None


# =====================================================================
# 3. SCHEDULES & ALARMS SCHEMAS
# =====================================================================
class ScheduleCreateRequest(BaseModel):
    device_id: int = Field(..., ge=1, le=12)
    command: str = Field(..., min_length=1, max_length=32)
    trigger_time: datetime

    @field_validator("command")
    @classmethod
    def normalize_command(cls, value: str) -> str:
        cleaned = value.strip().upper()
        allowed = {"ON", "OFF", "LOCK", "UNLOCK", "0", "1", "2", "3", "SPEED:0", "SPEED:1", "SPEED:2", "SPEED:3"}
        if cleaned not in allowed:
            raise ValueError(
                "Lệnh hẹn giờ phải thuộc: ON, OFF, 0..3 (hoặc SPEED:0..3), LOCK, UNLOCK."
            )
        return cleaned


class AlarmCreateRequest(BaseModel):
    time: str = Field(..., description="Giờ báo thức định dạng 24h HH:MM")
    label: str = Field(default="Báo thức", min_length=1, max_length=150)
    repeat_mode: Literal["once", "daily", "weekdays"] = "once"
    enabled: bool = True

    @field_validator("time")
    @classmethod
    def validate_hhmm(cls, value: str) -> str:
        cleaned = value.strip()
        if not TIME_HHMM_REGEX.match(cleaned):
            raise ValueError("Thời gian báo thức phải đúng định dạng 24h 'HH:MM' (00:00 - 23:59).")
        return cleaned


class AlarmUpdateRequest(BaseModel):
    time: Optional[str] = None
    label: Optional[str] = Field(default=None, min_length=1, max_length=150)
    repeat_mode: Optional[Literal["once", "daily", "weekdays"]] = None
    enabled: Optional[bool] = None

    @field_validator("time")
    @classmethod
    def validate_optional_hhmm(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if not TIME_HHMM_REGEX.match(cleaned):
            raise ValueError("Thời gian báo thức phải đúng định dạng 24h 'HH:MM' (00:00 - 23:59).")
        return cleaned


# =====================================================================
# 4. VOICE / CHAT AI SCHEMAS
# =====================================================================
class VoiceMessageRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)


class VoiceResponseData(BaseModel):
    reply: str
    reply_tts: str
    transcript: str
    intent: str
    slots: Dict[str, Any] = Field(default_factory=dict)
    requires_confirmation: bool = False

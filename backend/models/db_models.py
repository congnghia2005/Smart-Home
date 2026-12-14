"""Định nghĩa 8 bảng ORM trên Microsoft SQL Server (Unicode/NVARCHAR & DATETIME2 Asia/Ho_Chi_Minh)."""

from __future__ import annotations

from datetime import date, datetime
from typing import List, Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Unicode,
    UnicodeText,
)
from sqlalchemy.dialects.mssql import DATETIME2
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from backend.core.timezone import VN_TZ, now_vn, to_sql_naive_vn


class VNDateTime2(TypeDecorator):
    """Ánh xạ sang DATETIME2(3) trên SQL Server, luôn lưu và đọc theo múi giờ Asia/Ho_Chi_Minh."""

    impl = DATETIME2(precision=3)
    cache_ok = True

    def process_bind_param(self, value: Optional[datetime], dialect) -> Optional[datetime]:
        if value is None:
            return None
        return to_sql_naive_vn(value)

    def process_result_value(self, value: Optional[datetime], dialect) -> Optional[datetime]:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=VN_TZ)
        return value.astimezone(VN_TZ)


class Base(DeclarativeBase):
    """Lớp cơ sở cho toàn bộ 8 bảng SQLAlchemy ORM."""


class User(Base):
    """Bảng 1: users — Tài khoản người dùng & quản trị viên."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(Unicode(64), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="user")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(VNDateTime2(), nullable=False, default=now_vn)

    schedules: Mapped[List["Schedule"]] = relationship(back_populates="user")
    alarms: Mapped[List["Alarm"]] = relationship(back_populates="user")
    conversations: Mapped[List["Conversation"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    pending_suggestions: Mapped[List["PendingSuggestion"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class Room(Base):
    """Bảng 2: rooms — 4 phòng chuẩn theo docs/CONTRACT.md."""

    __tablename__ = "rooms"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    name: Mapped[str] = mapped_column(Unicode(100), nullable=False)
    slug: Mapped[str] = mapped_column(String(50), unique=True, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(VNDateTime2(), nullable=False, default=now_vn)

    devices: Mapped[List["Device"]] = relationship(back_populates="room")


class Device(Base):
    """Bảng 3: devices — 12 thiết bị chuẩn theo docs/CONTRACT.md."""

    __tablename__ = "devices"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    name: Mapped[str] = mapped_column(Unicode(120), nullable=False)
    room_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("rooms.id", ondelete="NO ACTION"), nullable=False, index=True
    )
    type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    gpio_pin: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="off")
    speed: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    last_source: Mapped[str] = mapped_column(String(32), nullable=False, default="boot")
    updated_at: Mapped[datetime] = mapped_column(VNDateTime2(), nullable=False, default=now_vn)

    room: Mapped["Room"] = relationship(back_populates="devices")
    history_entries: Mapped[List["DeviceHistory"]] = relationship(
        back_populates="device", cascade="all, delete-orphan"
    )
    schedules: Mapped[List["Schedule"]] = relationship(
        back_populates="device", cascade="all, delete-orphan"
    )


class DeviceHistory(Base):
    """Bảng 4: device_history — Lịch sử cảm biến & biến đổi trạng thái thiết bị."""

    __tablename__ = "device_history"
    __table_args__ = (
        Index("ix_device_history_device_id_timestamp", "device_id", "timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    device_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("devices.id", ondelete="CASCADE"), nullable=False
    )
    value1: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    value2: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    unit1: Mapped[Optional[str]] = mapped_column(Unicode(16), nullable=True)
    unit2: Mapped[Optional[str]] = mapped_column(Unicode(16), nullable=True)
    status_text: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    source: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    timestamp: Mapped[datetime] = mapped_column(VNDateTime2(), nullable=False, default=now_vn)

    device: Mapped["Device"] = relationship(back_populates="history_entries")


class Schedule(Base):
    """Bảng 5: schedules — Hẹn giờ điều khiển thiết bị."""

    __tablename__ = "schedules"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    device_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("devices.id", ondelete="CASCADE"), nullable=False, index=True
    )
    command: Mapped[str] = mapped_column(String(32), nullable=False)
    trigger_time: Mapped[datetime] = mapped_column(VNDateTime2(), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending", index=True)
    created_at: Mapped[datetime] = mapped_column(VNDateTime2(), nullable=False, default=now_vn)
    executed_at: Mapped[Optional[datetime]] = mapped_column(VNDateTime2(), nullable=True)

    user: Mapped[Optional["User"]] = relationship(back_populates="schedules")
    device: Mapped["Device"] = relationship(back_populates="schedules")


class Alarm(Base):
    """Bảng 6: alarms — Báo thức (once | daily | weekdays) kích hoạt Loa id=12 + Đèn Phòng Ngủ id=2."""

    __tablename__ = "alarms"
    __table_args__ = (
        CheckConstraint(
            "repeat_mode IN ('once', 'daily', 'weekdays')",
            name="ck_alarms_repeat_mode",
        ),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    label: Mapped[str] = mapped_column(Unicode(150), nullable=False, default="Báo thức")
    time: Mapped[str] = mapped_column(String(5), nullable=False, index=True)
    repeat_mode: Mapped[str] = mapped_column(String(16), nullable=False, default="once")
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    last_triggered_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    created_at: Mapped[datetime] = mapped_column(VNDateTime2(), nullable=False, default=now_vn)

    user: Mapped[Optional["User"]] = relationship(back_populates="alarms")


class Conversation(Base):
    """Bảng 7: conversations — Lịch sử hội thoại Giọng nói & Chat tiếng Việt (NVARCHAR)."""

    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    transcript: Mapped[str] = mapped_column(UnicodeText, nullable=False)
    reply: Mapped[str] = mapped_column(UnicodeText, nullable=False)
    reply_tts: Mapped[str] = mapped_column(UnicodeText, nullable=False)
    intent: Mapped[str] = mapped_column(String(64), nullable=False)
    slots_json: Mapped[str] = mapped_column(UnicodeText, nullable=False, default="{}")
    requires_confirmation: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    source: Mapped[str] = mapped_column(String(16), nullable=False, default="text")
    created_at: Mapped[datetime] = mapped_column(
        VNDateTime2(), nullable=False, default=now_vn, index=True
    )

    user: Mapped["User"] = relationship(back_populates="conversations")


class PendingSuggestion(Base):
    """Bảng 8: pending_suggestions — Gợi ý ngữ cảnh chủ động có thời hạn (expires_at)."""

    __tablename__ = "pending_suggestions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    suggestion_type: Mapped[str] = mapped_column(String(64), nullable=False)
    title: Mapped[str] = mapped_column(Unicode(150), nullable=False)
    message: Mapped[str] = mapped_column(Unicode(400), nullable=False)
    device_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("devices.id", ondelete="CASCADE"), nullable=True
    )
    action_payload: Mapped[str] = mapped_column(UnicodeText, nullable=False, default="{}")
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending", index=True)
    expires_at: Mapped[datetime] = mapped_column(VNDateTime2(), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(VNDateTime2(), nullable=False, default=now_vn)

    user: Mapped["User"] = relationship(back_populates="pending_suggestions")

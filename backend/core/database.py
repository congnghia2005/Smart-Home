"""Quản lý Engine, SessionLocal và hàm init_db() seed dữ liệu chuẩn lên Microsoft SQL Server."""

from __future__ import annotations

import logging
import re
from typing import Generator, List, Tuple

from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session, sessionmaker

from backend.core.config import get_settings
from backend.core.timezone import now_vn
from backend.models.db_models import Device, Room, User

logger = logging.getLogger(__name__)
DB_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_]+$")


def ensure_database_exists(db_name: str | None = None) -> None:
    """Tự động tạo database trên Microsoft SQL Server (qua master AUTOCOMMIT) nếu chưa tồn tại."""
    cfg = get_settings()
    target_db = (db_name or cfg.SQL_SERVER_DB).strip()
    if not DB_IDENTIFIER_RE.match(target_db):
        raise ValueError(f"Tên database SQL Server không hợp lệ: {target_db}")

    master_engine = create_engine(
        cfg.build_sqlalchemy_url(database_override="master"),
        isolation_level="AUTOCOMMIT",
        connect_args={"timeout": 10},
    )
    try:
        with master_engine.connect() as conn:
            exists = conn.execute(
                text("SELECT DB_ID(:db_name)"),
                {"db_name": target_db},
            ).scalar()
            if exists is None:
                conn.execute(text(f"CREATE DATABASE [{target_db}]"))
                logger.info("Created SQL Server database '[%s]'.", target_db)
    finally:
        master_engine.dispose()


settings = get_settings()

engine = create_engine(
    settings.build_sqlalchemy_url(),
    pool_size=15,
    max_overflow=25,
    pool_pre_ping=True,
    pool_recycle=1800,
    connect_args={"timeout": 10},
)

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)

# 4 Phòng chuẩn theo docs/CONTRACT.md
SEED_ROOMS: List[Tuple[int, str, str]] = [
    (1, "Phòng Khách", "living_room"),
    (2, "Phòng Ngủ", "bedroom"),
    (3, "Nhà Bếp", "kitchen"),
    (4, "Sân Vườn", "yard"),
]

# 12 Thiết bị chuẩn theo docs/CONTRACT.md:
# (id, name, room_id, type, gpio_pin, default_status, default_speed)
SEED_DEVICES: List[Tuple[int, str, int, str, int, str, int | None]] = [
    (1, "Đèn Phòng Khách", 1, "light", 18, "off", None),
    (2, "Đèn Phòng Ngủ", 2, "light", 19, "off", None),
    (3, "Đèn Bếp", 3, "light", 21, "off", None),
    (4, "Đèn Sân Vườn", 4, "light", 22, "off", None),
    (5, "Quạt Phòng Khách", 1, "fan", 26, "0", 0),
    (6, "Quạt Phòng Ngủ", 2, "fan", 25, "0", 0),
    (7, "Quạt Bếp", 3, "fan", 33, "0", 0),
    (8, "Quạt Thông Gió", 3, "fan", 32, "0", 0),
    (9, "Cảm biến Nhiệt ẩm", 1, "sensor", 4, "online", None),
    (10, "Cảm biến Ánh sáng", 4, "light_sensor", 35, "online", None),
    (11, "Cửa Chính", 1, "door_lock", 13, "locked", None),
    (12, "Loa Báo Thức", 2, "buzzer", 16, "off", None),
]


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency cung cấp phiên SQL Server đồng bộ cho mỗi request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db(password_hasher=None) -> None:
    """Seed idempotent 4 phòng, 12 thiết bị và tài khoản Admin từ .env vào SQL Server."""
    ensure_database_exists()
    if password_hasher is None:
        from backend.core.security import hash_password

        password_hasher = hash_password

    cfg = get_settings()
    now = now_vn()

    with SessionLocal() as db:
        for room_id, room_name, room_slug in SEED_ROOMS:
            existing_room = db.get(Room, room_id)
            if existing_room is None:
                db.add(Room(id=room_id, name=room_name, slug=room_slug, created_at=now))
            else:
                existing_room.name = room_name
                existing_room.slug = room_slug
        db.flush()

        for dev_id, dev_name, room_id, dev_type, gpio_pin, def_status, def_speed in SEED_DEVICES:
            existing_dev = db.get(Device, dev_id)
            if existing_dev is None:
                db.add(
                    Device(
                        id=dev_id,
                        name=dev_name,
                        room_id=room_id,
                        type=dev_type,
                        gpio_pin=gpio_pin,
                        status=def_status,
                        speed=def_speed,
                        last_source="boot",
                        updated_at=now,
                    )
                )
            else:
                existing_dev.name = dev_name
                existing_dev.room_id = room_id
                existing_dev.type = dev_type
                existing_dev.gpio_pin = gpio_pin

        admin_username = cfg.ADMIN_USERNAME.strip()
        existing_admin = db.scalar(select(User).where(User.username == admin_username))
        if existing_admin is None:
            admin_hash = password_hasher(cfg.ADMIN_PASSWORD.get_secret_value())
            db.add(
                User(
                    username=admin_username,
                    password_hash=admin_hash,
                    role="admin",
                    is_active=True,
                    created_at=now,
                )
            )
            logger.info("Seeded default admin account '%s'.", admin_username)

        db.commit()

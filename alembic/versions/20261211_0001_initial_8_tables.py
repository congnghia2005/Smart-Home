"""Initial 8 tables on Microsoft SQL Server (NVARCHAR + DATETIME2 Asia/Ho_Chi_Minh).

Revision ID: 20261211_0001
Revises: None
Create Date: 2026-12-11 11:05:00
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mssql

revision: str = "20261211_0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. users
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("username", sa.Unicode(length=64), nullable=False),
        sa.Column("password_hash", sa.String(length=128), nullable=False),
        sa.Column("role", sa.String(length=20), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", mssql.DATETIME2(precision=3), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_users_username", "users", ["username"], unique=True)

    # 2. rooms
    op.create_table(
        "rooms",
        sa.Column("id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("name", sa.Unicode(length=100), nullable=False),
        sa.Column("slug", sa.String(length=50), nullable=False),
        sa.Column("created_at", mssql.DATETIME2(precision=3), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_rooms_slug", "rooms", ["slug"], unique=True)

    # 3. devices
    op.create_table(
        "devices",
        sa.Column("id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("name", sa.Unicode(length=120), nullable=False),
        sa.Column("room_id", sa.Integer(), nullable=False),
        sa.Column("type", sa.String(length=32), nullable=False),
        sa.Column("gpio_pin", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("speed", sa.Integer(), nullable=True),
        sa.Column("last_source", sa.String(length=32), nullable=False),
        sa.Column("updated_at", mssql.DATETIME2(precision=3), nullable=False),
        sa.ForeignKeyConstraint(["room_id"], ["rooms.id"], ondelete="NO ACTION"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_devices_room_id", "devices", ["room_id"], unique=False)
    op.create_index("ix_devices_type", "devices", ["type"], unique=False)

    # 4. device_history
    op.create_table(
        "device_history",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("device_id", sa.Integer(), nullable=False),
        sa.Column("value1", sa.Float(), nullable=True),
        sa.Column("value2", sa.Float(), nullable=True),
        sa.Column("unit1", sa.Unicode(length=16), nullable=True),
        sa.Column("unit2", sa.Unicode(length=16), nullable=True),
        sa.Column("status_text", sa.String(length=32), nullable=True),
        sa.Column("source", sa.String(length=32), nullable=True),
        sa.Column("timestamp", mssql.DATETIME2(precision=3), nullable=False),
        sa.ForeignKeyConstraint(["device_id"], ["devices.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_device_history_device_id_timestamp",
        "device_history",
        ["device_id", "timestamp"],
        unique=False,
    )

    # 5. schedules
    op.create_table(
        "schedules",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=True),
        sa.Column("device_id", sa.Integer(), nullable=False),
        sa.Column("command", sa.String(length=32), nullable=False),
        sa.Column("trigger_time", mssql.DATETIME2(precision=3), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("created_at", mssql.DATETIME2(precision=3), nullable=False),
        sa.Column("executed_at", mssql.DATETIME2(precision=3), nullable=True),
        sa.ForeignKeyConstraint(["device_id"], ["devices.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_schedules_user_id", "schedules", ["user_id"], unique=False)
    op.create_index("ix_schedules_device_id", "schedules", ["device_id"], unique=False)
    op.create_index("ix_schedules_trigger_time", "schedules", ["trigger_time"], unique=False)
    op.create_index("ix_schedules_status", "schedules", ["status"], unique=False)

    # 6. alarms
    op.create_table(
        "alarms",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=True),
        sa.Column("label", sa.Unicode(length=150), nullable=False),
        sa.Column("time", sa.String(length=5), nullable=False),
        sa.Column("repeat_mode", sa.String(length=16), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("last_triggered_date", sa.Date(), nullable=True),
        sa.Column("created_at", mssql.DATETIME2(precision=3), nullable=False),
        sa.CheckConstraint(
            "repeat_mode IN ('once', 'daily', 'weekdays')",
            name="ck_alarms_repeat_mode",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_alarms_user_id", "alarms", ["user_id"], unique=False)
    op.create_index("ix_alarms_time", "alarms", ["time"], unique=False)

    # 7. conversations
    op.create_table(
        "conversations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("transcript", sa.UnicodeText(), nullable=False),
        sa.Column("reply", sa.UnicodeText(), nullable=False),
        sa.Column("reply_tts", sa.UnicodeText(), nullable=False),
        sa.Column("intent", sa.String(length=64), nullable=False),
        sa.Column("slots_json", sa.UnicodeText(), nullable=False),
        sa.Column("requires_confirmation", sa.Boolean(), nullable=False),
        sa.Column("source", sa.String(length=16), nullable=False),
        sa.Column("created_at", mssql.DATETIME2(precision=3), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_conversations_user_id", "conversations", ["user_id"], unique=False)
    op.create_index("ix_conversations_created_at", "conversations", ["created_at"], unique=False)

    # 8. pending_suggestions
    op.create_table(
        "pending_suggestions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("suggestion_type", sa.String(length=64), nullable=False),
        sa.Column("title", sa.Unicode(length=150), nullable=False),
        sa.Column("message", sa.Unicode(length=400), nullable=False),
        sa.Column("device_id", sa.Integer(), nullable=True),
        sa.Column("action_payload", sa.UnicodeText(), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("expires_at", mssql.DATETIME2(precision=3), nullable=False),
        sa.Column("created_at", mssql.DATETIME2(precision=3), nullable=False),
        sa.ForeignKeyConstraint(["device_id"], ["devices.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_pending_suggestions_user_id", "pending_suggestions", ["user_id"], unique=False
    )
    op.create_index(
        "ix_pending_suggestions_status", "pending_suggestions", ["status"], unique=False
    )
    op.create_index(
        "ix_pending_suggestions_expires_at",
        "pending_suggestions",
        ["expires_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_pending_suggestions_expires_at", table_name="pending_suggestions")
    op.drop_index("ix_pending_suggestions_status", table_name="pending_suggestions")
    op.drop_index("ix_pending_suggestions_user_id", table_name="pending_suggestions")
    op.drop_table("pending_suggestions")

    op.drop_index("ix_conversations_created_at", table_name="conversations")
    op.drop_index("ix_conversations_user_id", table_name="conversations")
    op.drop_table("conversations")

    op.drop_index("ix_alarms_time", table_name="alarms")
    op.drop_index("ix_alarms_user_id", table_name="alarms")
    op.drop_table("alarms")

    op.drop_index("ix_schedules_status", table_name="schedules")
    op.drop_index("ix_schedules_trigger_time", table_name="schedules")
    op.drop_index("ix_schedules_device_id", table_name="schedules")
    op.drop_index("ix_schedules_user_id", table_name="schedules")
    op.drop_table("schedules")

    op.drop_index("ix_device_history_device_id_timestamp", table_name="device_history")
    op.drop_table("device_history")

    op.drop_index("ix_devices_type", table_name="devices")
    op.drop_index("ix_devices_room_id", table_name="devices")
    op.drop_table("devices")

    op.drop_index("ix_rooms_slug", table_name="rooms")
    op.drop_table("rooms")

    op.drop_index("ix_users_username", table_name="users")
    op.drop_table("users")

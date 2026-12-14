"""Script làm sạch, chạy lại Alembic migration và seed 4 phòng + 12 thiết bị + Admin.

Cách chạy từ thư mục gốc dự án:
    python -m scripts.reset_db --yes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from alembic import command
from alembic.config import Config

from backend.core.database import init_db

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def reset_database() -> None:
    alembic_cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    print("[RESET_DB] Đang hạ schema xuống base (alembic downgrade base)...")
    command.downgrade(alembic_cfg, "base")
    print("[RESET_DB] Đang nâng schema lên head (alembic upgrade head)...")
    command.upgrade(alembic_cfg, "head")
    print("[RESET_DB] Đang seed 4 phòng, 12 thiết bị và tài khoản Admin...")
    init_db()
    print("[RESET_DB] Hoàn tất làm mới toàn bộ 8 bảng trên Microsoft SQL Server.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Reset và seed lại Microsoft SQL Server.")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Xác nhận xóa dữ liệu cũ và khởi tạo lại toàn bộ 8 bảng.",
    )
    args = parser.parse_args()

    if not args.yes:
        answer = input(
            "CẢNH BÁO: Thao tác này sẽ xóa toàn bộ dữ liệu hiện tại trong SmartHomeDB. "
            "Nhập 'YES' để tiếp tục: "
        ).strip()
        if answer != "YES":
            print("[RESET_DB] Đã hủy thao tác.")
            return 1

    reset_database()
    return 0


if __name__ == "__main__":
    sys.exit(main())

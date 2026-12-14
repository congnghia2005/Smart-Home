"""Bảo mật mật khẩu với bcrypt==4.0.1 (8–64 ký tự, <= 72 bytes UTF-8) và xác thực JWT."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hmac
from typing import Any, Dict, Optional

import bcrypt
from fastapi import Depends, Request
import jwt
from jwt import ExpiredSignatureError, InvalidTokenError
from sqlalchemy.orm import Session

from backend.core.config import get_settings
from backend.core.database import get_db
from backend.core.responses import AppException
from backend.models.db_models import User

MIN_PASSWORD_CHARS = 8
MAX_PASSWORD_CHARS = 64
MAX_BCRYPT_UTF8_BYTES = 72


def validate_password_policy(password: str) -> bytes:
    """Kiểm tra độ dài mật khẩu 8–64 ký tự và không vượt quá 72 bytes UTF-8 của bcrypt."""
    if not isinstance(password, str):
        raise AppException(400, "VALIDATION_ERROR", "Mật khẩu không hợp lệ.")

    char_len = len(password)
    if char_len < MIN_PASSWORD_CHARS or char_len > MAX_PASSWORD_CHARS:
        raise AppException(
            400,
            "VALIDATION_ERROR",
            f"Mật khẩu phải có độ dài từ {MIN_PASSWORD_CHARS} đến {MAX_PASSWORD_CHARS} ký tự.",
        )

    pw_bytes = password.encode("utf-8")
    if len(pw_bytes) > MAX_BCRYPT_UTF8_BYTES:
        raise AppException(
            400,
            "VALIDATION_ERROR",
            f"Mật khẩu vượt quá giới hạn {MAX_BCRYPT_UTF8_BYTES} bytes UTF-8 của chuẩn bcrypt.",
        )
    return pw_bytes


def hash_password(password: str) -> str:
    """Băm mật khẩu trực tiếp bằng bcrypt.hashpw sau khi kiểm tra chính sách độ dài."""
    pw_bytes = validate_password_policy(password)
    hashed = bcrypt.hashpw(pw_bytes, bcrypt.gensalt(rounds=12))
    return hashed.decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Kiểm tra mật khẩu đăng nhập an toàn (chặn > 72 bytes UTF-8 để không gây lỗi bcrypt)."""
    if not isinstance(plain_password, str) or not password_hash:
        return False
    if len(plain_password) < MIN_PASSWORD_CHARS or len(plain_password) > MAX_PASSWORD_CHARS:
        return False

    pw_bytes = plain_password.encode("utf-8")
    if len(pw_bytes) > MAX_BCRYPT_UTF8_BYTES:
        return False

    try:
        return bcrypt.checkpw(pw_bytes, password_hash.encode("utf-8"))
    except ValueError:
        return False


def verify_invite_code(candidate_code: str) -> bool:
    """So sánh thời gian hằng số (constant-time) cho REGISTER_INVITE_CODE."""
    expected = get_settings().REGISTER_INVITE_CODE.get_secret_value()
    return hmac.compare_digest(candidate_code.encode("utf-8"), expected.encode("utf-8"))


def create_access_token(user_id: int, username: str, role: str) -> str:
    """Tạo JWT Access Token có thời hạn JWT_EXPIRE_MINUTES."""
    cfg = get_settings()
    now_utc = datetime.now(timezone.utc)
    expire_utc = now_utc + timedelta(minutes=cfg.JWT_EXPIRE_MINUTES)
    payload: Dict[str, Any] = {
        "sub": str(user_id),
        "username": username,
        "role": role,
        "iat": int(now_utc.timestamp()),
        "exp": int(expire_utc.timestamp()),
    }
    return jwt.encode(
        payload,
        cfg.JWT_SECRET_KEY.get_secret_value(),
        algorithm=cfg.JWT_ALGORITHM,
    )


def decode_access_token(token: str) -> Dict[str, Any]:
    """Giải mã và xác thực chữ ký / hạn dùng của JWT Access Token."""
    if not token or not token.strip():
        raise AppException(401, "UNAUTHORIZED", "Thiếu mã xác thực JWT.")

    cfg = get_settings()
    cleaned = token.strip()
    if cleaned.lower().startswith("bearer "):
        cleaned = cleaned[7:].strip()

    try:
        payload = jwt.decode(
            cleaned,
            cfg.JWT_SECRET_KEY.get_secret_value(),
            algorithms=[cfg.JWT_ALGORITHM],
        )
    except ExpiredSignatureError as exc:
        raise AppException(401, "UNAUTHORIZED", "Phiên đăng nhập đã hết hạn.") from exc
    except InvalidTokenError as exc:
        raise AppException(401, "UNAUTHORIZED", "Mã xác thực JWT không hợp lệ.") from exc

    if "sub" not in payload:
        raise AppException(401, "UNAUTHORIZED", "Payload JWT thiếu định danh người dùng.")
    return payload


def extract_bearer_token(authorization_header: Optional[str]) -> str:
    """Tách chuỗi Bearer token từ header Authorization."""
    if not authorization_header:
        raise AppException(401, "UNAUTHORIZED", "Yêu cầu đăng nhập (thiếu Authorization header).")
    parts = authorization_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise AppException(
            401, "UNAUTHORIZED", "Định dạng Authorization phải là 'Bearer <token>'."
        )
    return parts[1].strip()


def get_current_user(
    request: Request,
    db: Session = Depends(get_db),
) -> User:
    """Dependency đồng bộ (def) xác thực JWT và tải User đang hoạt động từ SQL Server."""
    token = extract_bearer_token(request.headers.get("Authorization"))
    payload = decode_access_token(token)

    try:
        user_id = int(payload["sub"])
    except (TypeError, ValueError) as exc:
        raise AppException(401, "UNAUTHORIZED", "Định danh người dùng trong JWT không hợp lệ.") from exc

    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise AppException(
            401, "UNAUTHORIZED", "Tài khoản không tồn tại hoặc đã bị vô hiệu hóa."
        )
    return user

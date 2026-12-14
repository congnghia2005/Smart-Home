"""Router 2: Xác thực (/api/auth) — Đăng ký (REGISTER_INVITE_CODE), Đăng nhập (bcrypt + JWT) & Rate Limit."""

from fastapi import APIRouter, Depends, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.core.rate_limit import limiter
from backend.core.responses import AppException, ok_response
from backend.core.security import (
    create_access_token,
    get_current_user,
    hash_password,
    verify_invite_code,
    verify_password,
)
from backend.core.timezone import now_vn
from backend.models.db_models import User
from backend.schemas.api_schemas import LoginRequest, RegisterRequest

router = APIRouter(prefix="/api/auth", tags=["2. Auth"])


def _serialize_user(user: User) -> dict:
    return {
        "id": user.id,
        "username": user.username,
        "role": user.role,
        "is_active": user.is_active,
        "created_at": user.created_at.isoformat() if user.created_at else now_vn().isoformat(),
    }


@router.post("/register")
@limiter.limit("5/minute")
def register_user(
    request: Request,
    payload: RegisterRequest,
    db: Session = Depends(get_db),
):
    """Đăng ký tài khoản mới có bảo vệ bằng REGISTER_INVITE_CODE, bcrypt <= 72 bytes và slowapi."""
    if not verify_invite_code(payload.invite_code.strip()):
        raise AppException(
            403,
            "INVALID_INVITE_CODE",
            "Mã mời đăng ký (invite_code) không chính xác.",
        )

    username = payload.username.strip()
    existing = db.scalar(select(User).where(User.username == username))
    if existing is not None:
        raise AppException(409, "CONFLICT", f"Tên đăng nhập '{username}' đã tồn tại.")

    password_hash = hash_password(payload.password)
    new_user = User(
        username=username,
        password_hash=password_hash,
        role="user",
        is_active=True,
        created_at=now_vn(),
    )
    db.add(new_user)
    db.commit()
    db.refresh(new_user)

    token = create_access_token(
        user_id=new_user.id,
        username=new_user.username,
        role=new_user.role,
    )
    return ok_response(
        data={
            "access_token": token,
            "token_type": "bearer",
            "user": _serialize_user(new_user),
        },
        message="Đăng ký tài khoản thành công.",
        status_code=201,
    )


@router.post("/login")
@limiter.limit("10/minute")
def login_user(
    request: Request,
    payload: LoginRequest,
    db: Session = Depends(get_db),
):
    """Đăng nhập xác thực bcrypt và cấp JWT Access Token (gắn slowapi chống brute-force)."""
    username = payload.username.strip()
    user = db.scalar(select(User).where(User.username == username))
    if user is None or not user.is_active or not verify_password(payload.password, user.password_hash):
        raise AppException(
            401,
            "UNAUTHORIZED",
            "Tên đăng nhập hoặc mật khẩu không chính xác.",
        )

    token = create_access_token(
        user_id=user.id,
        username=user.username,
        role=user.role,
    )
    return ok_response(
        data={
            "access_token": token,
            "token_type": "bearer",
            "user": _serialize_user(user),
        },
        message="Đăng nhập thành công.",
    )


@router.get("/me")
def get_me(current_user: User = Depends(get_current_user)):
    """Lấy thông tin tài khoản hiện tại từ JWT."""
    return ok_response(
        data={"user": _serialize_user(current_user)},
        message="OK",
    )

"""Quản lý Socket.IO AsyncServer (Engine.IO v4), xác thực JWT khi kết nối và cầu nối thread-safe."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Optional
from urllib.parse import parse_qs

import socketio
from socketio.exceptions import ConnectionRefusedError as SocketConnectionRefusedError

from backend.core.database import SessionLocal
from backend.core.responses import AppException
from backend.core.security import decode_access_token
from backend.models.db_models import User

logger = logging.getLogger(__name__)

sio = socketio.AsyncServer(
    async_mode="asgi",
    cors_allowed_origins="*",
    logger=False,
    engineio_logger=False,
)


def _load_active_user_sync(user_id: int) -> Optional[Dict[str, Any]]:
    """Truy vấn đồng bộ SQL Server kiểm tra user còn hoạt động (chạy qua asyncio.to_thread)."""
    with SessionLocal() as db:
        user = db.get(User, user_id)
        if user is None or not user.is_active:
            return None
        return {"user_id": user.id, "username": user.username, "role": user.role}


def _extract_socket_jwt(environ: Dict[str, Any], auth: Any) -> Optional[str]:
    """Trích xuất JWT từ object auth, header Authorization hoặc query string."""
    if isinstance(auth, dict):
        token = auth.get("token") or auth.get("access_token")
        if isinstance(token, str) and token.strip():
            return token.strip()

    auth_header = environ.get("HTTP_AUTHORIZATION")
    if isinstance(auth_header, str) and auth_header.strip():
        return auth_header.strip()

    query_str = environ.get("QUERY_STRING", "")
    if isinstance(query_str, str) and query_str:
        parsed = parse_qs(query_str)
        token_list = parsed.get("token")
        if token_list and token_list[0].strip():
            return token_list[0].strip()

    return None


class SocketManager:
    """Quản lý vòng lặp asyncio chính để thread paho-mqtt và workers phát sự kiện Socket.IO an toàn."""

    def __init__(self, server: socketio.AsyncServer) -> None:
        self.sio = server
        self._main_loop: Optional[asyncio.AbstractEventLoop] = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._main_loop = loop

    def clear_loop(self) -> None:
        self._main_loop = None

    def emit_from_thread(self, event_name: str, payload: Dict[str, Any]) -> None:
        """Đẩy coroutine sio.emit về event loop chính thông qua asyncio.run_coroutine_threadsafe."""
        loop = self._main_loop
        if loop is None or loop.is_closed() or not loop.is_running():
            return
        try:
            future = asyncio.run_coroutine_threadsafe(
                self.sio.emit(event_name, payload),
                loop,
            )
            future.add_done_callback(self._log_emit_exception)
        except RuntimeError as exc:
            logger.warning("Không thể phát sự kiện Socket.IO '%s': %s", event_name, exc)

    @staticmethod
    def _log_emit_exception(future: asyncio.Future) -> None:
        if future.cancelled():
            return
        exc = future.exception()
        if exc is not None:
            logger.error("Lỗi khi phát sự kiện Socket.IO: %s", exc)


socket_manager = SocketManager(sio)


@sio.event
async def connect(sid: str, environ: Dict[str, Any], auth: Any = None) -> bool:
    """Bắt buộc kiểm tra JWT hợp lệ khi client kết nối Socket.IO."""
    raw_token = _extract_socket_jwt(environ, auth)
    if not raw_token:
        raise SocketConnectionRefusedError("UNAUTHORIZED: Thiếu JWT token khi kết nối Socket.IO.")

    try:
        payload = decode_access_token(raw_token)
        user_id = int(payload["sub"])
    except (AppException, ValueError, TypeError) as exc:
        raise SocketConnectionRefusedError("UNAUTHORIZED: JWT không hợp lệ hoặc đã hết hạn.") from exc

    user_info = await asyncio.to_thread(_load_active_user_sync, user_id)
    if user_info is None:
        raise SocketConnectionRefusedError("UNAUTHORIZED: Tài khoản không hợp lệ.")

    await sio.save_session(sid, user_info)
    logger.info("Socket.IO client connected: sid=%s user=%s", sid, user_info["username"])
    return True


@sio.event
async def disconnect(sid: str) -> None:
    logger.info("Socket.IO client disconnected: sid=%s", sid)

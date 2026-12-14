"""Ngoại lệ nghiệp vụ và hàm đóng gói JSON chuẩn theo docs/CONTRACT.md (Mục 6.1)."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse


class AppException(Exception):
    """Ngoại lệ chuẩn của hệ thống Nhà Thông Minh, ánh xạ sang phong bì lỗi REST API."""

    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        data: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.data = data


def ok_response(
    data: Any = None,
    message: str = "Thao tác thành công",
    status_code: int = 200,
) -> JSONResponse | Dict[str, Any]:
    """Tạo phong bì JSON chuẩn cho kết quả thành công."""
    payload = {
        "status": "success",
        "error_code": None,
        "message": message,
        "data": jsonable_encoder(data),
    }
    if status_code == 200:
        return payload
    return JSONResponse(status_code=status_code, content=payload)


def error_response(
    status_code: int,
    error_code: str,
    message: str,
    data: Any = None,
) -> JSONResponse:
    """Tạo phong bì JSONResponse chuẩn cho mọi mã lỗi HTTP."""
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "error",
            "error_code": error_code,
            "message": message,
            "data": jsonable_encoder(data) if data is not None else None,
        },
    )

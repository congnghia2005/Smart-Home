"""Router 10: Gợi ý Ngữ cảnh Chủ động (/api/context) — đọc, chấp nhận thực thi hoặc bỏ qua."""

import json

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.core.responses import AppException, ok_response
from backend.core.security import get_current_user
from backend.core.timezone import now_vn
from backend.models.db_models import PendingSuggestion, User
from backend.services.mqtt_service import mqtt_service

router = APIRouter(prefix="/api/context", tags=["10. Context Suggestions"])


def _serialize_suggestion(item: PendingSuggestion) -> dict:
    try:
        action_obj = json.loads(item.action_payload) if item.action_payload else {}
    except json.JSONDecodeError:
        action_obj = {}
    return {
        "id": item.id,
        "suggestion_type": item.suggestion_type,
        "title": item.title,
        "message": item.message,
        "device_id": item.device_id,
        "action": action_obj,
        "status": item.status,
        "expires_at": item.expires_at.isoformat() if item.expires_at else "",
        "created_at": item.created_at.isoformat() if item.created_at else "",
    }


@router.get("/suggestions")
def list_active_suggestions(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Lấy danh sách gợi ý ngữ cảnh còn hiệu lực (expires_at > now_vn) của người dùng."""
    now = now_vn()
    rows = db.scalars(
        select(PendingSuggestion)
        .where(
            PendingSuggestion.user_id == current_user.id,
            PendingSuggestion.status == "pending",
            PendingSuggestion.expires_at > now,
        )
        .order_by(PendingSuggestion.created_at.desc())
    ).all()

    return ok_response(
        data={"suggestions": [_serialize_suggestion(s) for s in rows]},
        message="OK",
    )


@router.post("/suggestions/{suggestion_id}/accept")
def accept_suggestion(
    suggestion_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Chấp nhận gợi ý, gửi lệnh điều khiển tới ESP32 chờ ACK rồi đánh dấu accepted."""
    item = db.get(PendingSuggestion, suggestion_id)
    if item is None or item.user_id != current_user.id:
        raise AppException(404, "NOT_FOUND", f"Không tìm thấy gợi ý id={suggestion_id}.")

    if item.status != "pending" or item.expires_at <= now_vn():
        item.status = "expired" if item.status == "pending" else item.status
        db.commit()
        raise AppException(400, "VALIDATION_ERROR", "Gợi ý này đã hết hạn hoặc đã được xử lý.")

    try:
        cmd = json.loads(item.action_payload)
    except json.JSONDecodeError as exc:
        raise AppException(500, "INTERNAL_ERROR", "Cấu hình hành động của gợi ý bị lỗi.") from exc

    device_id = int(cmd.get("device_id") or item.device_id or 0)
    ack_data = mqtt_service.send_device_command(
        device_id=device_id,
        state=cmd.get("state"),
        speed=cmd.get("speed"),
        action=cmd.get("action"),
    )

    item.status = "accepted"
    db.commit()
    return ok_response(
        data={"suggestion": _serialize_suggestion(item), "device": ack_data},
        message="Đã thực thi gợi ý thành công.",
    )


@router.post("/suggestions/{suggestion_id}/dismiss")
def dismiss_suggestion(
    suggestion_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Bỏ qua gợi ý ngữ cảnh."""
    item = db.get(PendingSuggestion, suggestion_id)
    if item is None or item.user_id != current_user.id:
        raise AppException(404, "NOT_FOUND", f"Không tìm thấy gợi ý id={suggestion_id}.")

    item.status = "dismissed"
    db.commit()
    return ok_response(
        data={"suggestion": _serialize_suggestion(item)},
        message="Đã bỏ qua gợi ý.",
    )

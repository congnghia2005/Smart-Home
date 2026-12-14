"""Router 9: Giọng nói & Chat AI (/api/voice) — kiểm tra WAV <= 5MB / <= 10.5s & lưu NVARCHAR."""

import asyncio
from email.parser import BytesParser
from email import policy as email_policy
import json
from typing import Optional

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from agent.pipeline import PipelineOutput, SmartHomePipeline, inspect_wav_duration_seconds
from backend.core.config import get_settings
from backend.core.database import SessionLocal, get_db
from backend.core.responses import AppException, ok_response
from backend.core.security import decode_access_token, extract_bearer_token, get_current_user
from backend.core.timezone import now_vn
from backend.models.db_models import Conversation, User
from backend.schemas.api_schemas import VoiceMessageRequest

router = APIRouter(prefix="/api/voice", tags=["9. Voice & Chat AI"])


def _extract_wav_from_multipart_or_raw(content_type: str, raw_body: bytes) -> bytes:
    """Giải mã file âm thanh từ multipart/form-data (thư viện chuẩn Python) hoặc raw audio/wav."""
    ct_lower = content_type.lower()
    if "multipart/form-data" in ct_lower:
        header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
        msg = BytesParser(policy=email_policy.HTTP).parsebytes(header_block + raw_body)
        if not msg.is_multipart():
            raise AppException(400, "VALIDATION_ERROR", "Dữ liệu multipart/form-data không hợp lệ.")

        for part in msg.iter_parts():
            if part.get_content_disposition() == "form-data":
                field_name = part.get_param("name", header="content-disposition")
                if field_name in ("file", "audio") or part.get_filename():
                    payload = part.get_payload(decode=True)
                    if payload:
                        return payload
        raise AppException(
            400,
            "VALIDATION_ERROR",
            "Không tìm thấy trường 'file' chứa âm thanh WAV trong biểu mẫu tải lên.",
        )

    if not raw_body:
        raise AppException(400, "VALIDATION_ERROR", "Nội dung file âm thanh trống.")
    return raw_body


def _save_conversation(
    db: Session,
    user_id: int,
    pipeline: SmartHomePipeline,
    output: PipelineOutput,
    source: str,
) -> Conversation:
    masked_transcript = pipeline.mask_sensitive_transcript(output.transcript)
    conv = Conversation(
        user_id=user_id,
        transcript=masked_transcript,
        reply=output.reply,
        reply_tts=output.reply_tts,
        intent=output.intent,
        slots_json=json.dumps(output.slots, ensure_ascii=False),
        requires_confirmation=output.requires_confirmation,
        source=source,
        created_at=now_vn(),
    )
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return conv


@router.post("/message")
def post_voice_text_message(
    request: Request,
    payload: VoiceMessageRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Xử lý tin nhắn văn bản tiếng Việt qua AI Pipeline và lưu lịch sử vào SQL Server."""
    pipeline: SmartHomePipeline = request.app.state.pipeline
    output = pipeline.process_text(user_id=current_user.id, text=payload.text)
    _save_conversation(db, current_user.id, pipeline, output, source="text")

    res_dict = output.to_dict()
    res_dict["transcript"] = pipeline.mask_sensitive_transcript(res_dict["transcript"])
    return ok_response(data=res_dict, message="OK")


@router.post(
    "/upload",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "file": {"type": "string", "format": "binary"},
                        },
                        "required": ["file"],
                    }
                }
            },
        }
    },
)
async def upload_voice_audio(request: Request):
    """Nhận file WAV <= 5 MB và thời lượng <= 10.5 giây, chạy STT -> NLU -> DM -> NLG."""
    token = extract_bearer_token(request.headers.get("Authorization"))
    jwt_payload = decode_access_token(token)
    try:
        user_id = int(jwt_payload["sub"])
    except (TypeError, ValueError) as exc:
        raise AppException(401, "UNAUTHORIZED", "Định danh người dùng không hợp lệ.") from exc

    cfg = get_settings()
    max_audio_bytes = int(cfg.MAX_AUDIO_MB * 1024 * 1024)
    multipart_overhead = 65536

    content_length_hdr = request.headers.get("content-length")
    if content_length_hdr and content_length_hdr.isdigit():
        if int(content_length_hdr) > (max_audio_bytes + multipart_overhead):
            raise AppException(
                413,
                "AUDIO_TOO_LARGE",
                f"Kích thước tải lên vượt quá giới hạn {cfg.MAX_AUDIO_MB} MB.",
            )

    chunks = bytearray()
    async for chunk in request.stream():
        chunks.extend(chunk)
        if len(chunks) > (max_audio_bytes + multipart_overhead):
            raise AppException(
                413,
                "AUDIO_TOO_LARGE",
                f"File âm thanh vượt quá giới hạn {cfg.MAX_AUDIO_MB} MB.",
            )

    content_type = request.headers.get("content-type", "")
    wav_bytes = _extract_wav_from_multipart_or_raw(content_type, bytes(chunks))

    if len(wav_bytes) > max_audio_bytes:
        raise AppException(
            413,
            "AUDIO_TOO_LARGE",
            f"File WAV vượt quá giới hạn {cfg.MAX_AUDIO_MB} MB.",
        )

    try:
        duration_sec = inspect_wav_duration_seconds(wav_bytes)
    except ValueError as exc:
        raise AppException(400, "VALIDATION_ERROR", str(exc)) from exc

    if duration_sec > cfg.MAX_AUDIO_SECONDS:
        raise AppException(
            400,
            "AUDIO_TOO_LONG",
            f"Thời lượng file âm thanh ({duration_sec:.2f}s) vượt quá giới hạn {cfg.MAX_AUDIO_SECONDS}s.",
        )

    pipeline: SmartHomePipeline = request.app.state.pipeline

    def _run_sync() -> dict:
        with SessionLocal() as db:
            user: Optional[User] = db.get(User, user_id)
            if user is None or not user.is_active:
                raise AppException(401, "UNAUTHORIZED", "Tài khoản không hợp lệ.")
            output = pipeline.process_audio_bytes(user_id=user.id, wav_bytes=wav_bytes)
            _save_conversation(db, user.id, pipeline, output, source="audio")
            res_dict = output.to_dict()
            res_dict["transcript"] = pipeline.mask_sensitive_transcript(res_dict["transcript"])
            return res_dict

    result_data = await asyncio.to_thread(_run_sync)
    return ok_response(data=result_data, message="OK")


@router.get("/conversations")
def list_conversations(
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Lấy lịch sử hội thoại của người dùng theo thứ tự thời gian cũ -> mới để hiển thị khung Chat."""
    rows = db.scalars(
        select(Conversation)
        .where(Conversation.user_id == current_user.id)
        .order_by(desc(Conversation.created_at))
        .limit(limit)
    ).all()

    chronological = list(reversed(rows))
    items = []
    for c in chronological:
        try:
            slots_obj = json.loads(c.slots_json) if c.slots_json else {}
        except json.JSONDecodeError:
            slots_obj = {}
        items.append(
            {
                "id": c.id,
                "transcript": c.transcript,
                "reply": c.reply,
                "reply_tts": c.reply_tts,
                "intent": c.intent,
                "slots": slots_obj,
                "requires_confirmation": c.requires_confirmation,
                "source": c.source,
                "created_at": c.created_at.isoformat() if c.created_at else "",
            }
        )

    return ok_response(
        data={"count": len(items), "conversations": items},
        message="OK",
    )

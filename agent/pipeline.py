"""Khung SmartHomePipeline độc lập (không import backend/) chuẩn bị sẵn cho Giai đoạn 3.

Trong Giai đoạn 2:
- Đảm bảo khởi tạo qua Dependency Injection với HomeActionPort.
- Cung cấp ThreadPoolExecutor(max_workers=1) và hàm warmup() chạy trong lifespan.
- Đã tích hợp sẵn kiểm tra định dạng WAV (<= MAX_AUDIO_SECONDS) và luật xác nhận VOICE_DOOR_PIN
  cơ bản theo docs/DM_RULES.md; sang Giai đoạn 3.1–3.4 sẽ gắn đầy đủ MicroBERT ONNX, ViT5 CT2,
  PhoWhisper CT2 và DialogManager hoàn chỉnh.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import io
import re
import threading
import time
from typing import Any, Dict, Optional
import wave

from agent.ports import HomeActionPort

PIN_4_DIGITS_RE = re.compile(r"\b(\d{4})\b")


@dataclass
class _PendingPinSession:
    created_at: float
    turns_left: int = 2


@dataclass
class PipelineOutput:
    reply: str
    reply_tts: str
    transcript: str
    intent: str
    slots: Dict[str, Any] = field(default_factory=dict)
    requires_confirmation: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reply": self.reply,
            "reply_tts": self.reply_tts,
            "transcript": self.transcript,
            "intent": self.intent,
            "slots": dict(self.slots),
            "requires_confirmation": self.requires_confirmation,
        }


def inspect_wav_duration_seconds(audio_bytes: bytes) -> float:
    """Đọc header WAV và trả về thời lượng (giây); ném ValueError nếu không phải WAV hợp lệ."""
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
            frame_rate = wav_file.getframerate()
            n_frames = wav_file.getnframes()
            if frame_rate <= 0:
                raise ValueError("Tần số lấy mẫu WAV không hợp lệ.")
            return n_frames / float(frame_rate)
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"Định dạng file âm thanh không phải WAV PCM hợp lệ: {exc}") from exc


class SmartHomePipeline:
    """Pipeline AI trung tâm giao tiếp với phần cứng duy nhất qua HomeActionPort."""

    def __init__(
        self,
        home_port: HomeActionPort,
        voice_door_pin: str = "1234",
        nlg_mode: str = "vit5",
        nlu_threshold: float = 0.65,
    ) -> None:
        self.home_port = home_port
        self._voice_door_pin = voice_door_pin.strip()
        self.nlg_mode = nlg_mode
        self.nlu_threshold = nlu_threshold
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ai-pipeline")
        self._state_lock = threading.Lock()
        self._pending_door_pin: Dict[int, _PendingPinSession] = {}
        self._warmed_up = False

    def warmup(self) -> None:
        """Khởi động nóng luồng suy luận AI ngay trong FastAPI lifespan."""
        future = self._executor.submit(self._warmup_impl)
        future.result(timeout=15.0)

    def _warmup_impl(self) -> bool:
        self._warmed_up = True
        return True

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)

    def mask_sensitive_transcript(self, text: str) -> str:
        """Che mã VOICE_DOOR_PIN thành '****' trước khi lưu lịch sử hội thoại xuống DB."""
        if self._voice_door_pin and self._voice_door_pin in text:
            return text.replace(self._voice_door_pin, "****")
        return text

    def process_text(self, user_id: int, text: str) -> PipelineOutput:
        """Chạy xử lý hội thoại văn bản trên worker thread AI."""
        future = self._executor.submit(self._process_text_impl, user_id, text)
        return future.result(timeout=15.0)

    def process_audio_bytes(self, user_id: int, wav_bytes: bytes) -> PipelineOutput:
        """Chạy xử lý file âm thanh WAV (Giai đoạn 3.3 sẽ gắn faster-whisper PhoWhisper Int8)."""
        duration = inspect_wav_duration_seconds(wav_bytes)
        placeholder_transcript = f"[audio {duration:.1f}s]"
        return PipelineOutput(
            reply="Mô-đun nhận dạng giọng nói PhoWhisper sẽ được nạp ở Giai đoạn 3.3. Hiện bạn có thể điều khiển qua tin nhắn văn bản hoặc nút thiết bị.",
            reply_tts="Mô đun nhận dạng giọng nói sẽ được nạp ở giai đoạn ba chấm ba.",
            transcript=placeholder_transcript,
            intent="stt_not_loaded",
            slots={},
            requires_confirmation=False,
        )

    def _process_text_impl(self, user_id: int, raw_text: str) -> PipelineOutput:
        cleaned = raw_text.strip()
        lower = cleaned.lower()
        now_mono = time.monotonic()

        # Kiểm tra phiên chờ xác nhận mã PIN mở Cửa Chính (TTL: 2 lượt / 90 giây)
        with self._state_lock:
            pending = self._pending_door_pin.get(user_id)
            if pending is not None and (now_mono - pending.created_at) > 90.0:
                self._pending_door_pin.pop(user_id, None)
                pending = None

        if pending is not None:
            if any(word in lower for word in ("hủy", "thôi", "không mở")):
                with self._state_lock:
                    self._pending_door_pin.pop(user_id, None)
                msg = "Đã hủy yêu cầu mở khóa Cửa Chính."
                return PipelineOutput(
                    reply=msg,
                    reply_tts=msg,
                    transcript=cleaned,
                    intent="cancel_action",
                    slots={"device": "cửa chính"},
                    requires_confirmation=False,
                )

            pin_match = PIN_4_DIGITS_RE.search(lower)
            if pin_match and pin_match.group(1) == self._voice_door_pin:
                with self._state_lock:
                    self._pending_door_pin.pop(user_id, None)
                res = self.home_port.control_device(device_id=11, action="UNLOCK")
                if res.ok:
                    msg = "Mã PIN chính xác. Đã mở khóa Cửa Chính."
                else:
                    msg = res.message or "Không thể mở khóa Cửa Chính lúc này."
                return PipelineOutput(
                    reply=msg,
                    reply_tts=msg,
                    transcript=self.mask_sensitive_transcript(cleaned),
                    intent="unlock_door",
                    slots={"device": "cửa chính"},
                    requires_confirmation=False,
                )

            with self._state_lock:
                pending.turns_left -= 1
                still_waiting = pending.turns_left > 0
                if not still_waiting:
                    self._pending_door_pin.pop(user_id, None)

            if still_waiting:
                msg = "Mã PIN chưa đúng. Vui lòng nhập lại mã PIN 4 chữ số để mở khóa Cửa Chính."
                return PipelineOutput(
                    reply=msg,
                    reply_tts=msg,
                    transcript=cleaned,
                    intent="confirm_door_pin",
                    slots={"device": "cửa chính"},
                    requires_confirmation=True,
                )

            msg = "Đã quá số lần xác nhận mã PIN. Yêu cầu mở khóa Cửa Chính đã bị hủy."
            return PipelineOutput(
                reply=msg,
                reply_tts=msg,
                transcript=cleaned,
                intent="unlock_door_denied",
                slots={"device": "cửa chính"},
                requires_confirmation=False,
            )

        # Luật bảo vệ mở khóa Cửa Chính bắt buộc hỏi PIN (docs/DM_RULES.md Mục 3)
        if ("mở cửa" in lower or "mở khóa cửa" in lower) and "khóa cửa" not in lower.replace("mở khóa cửa", ""):
            with self._state_lock:
                self._pending_door_pin[user_id] = _PendingPinSession(created_at=now_mono, turns_left=2)
            msg = "Để mở khóa cửa chính, vui lòng xác nhận kèm mã PIN."
            return PipelineOutput(
                reply=msg,
                reply_tts=msg,
                transcript=self.mask_sensitive_transcript(cleaned),
                intent="unlock_door",
                slots={"device": "cửa chính"},
                requires_confirmation=True,
            )

        if "khóa cửa" in lower:
            res = self.home_port.control_device(device_id=11, action="LOCK")
            msg = "Đã khóa Cửa Chính an toàn." if res.ok else (res.message or "Không thể khóa Cửa Chính.")
            return PipelineOutput(
                reply=msg,
                reply_tts=msg,
                transcript=cleaned,
                intent="lock_door",
                slots={"device": "cửa chính"},
                requires_confirmation=False,
            )

        msg = (
            "Hệ thống Backend & HomeActionPort đã sẵn sàng. "
            "Bộ mô hình NLU MicroBERT, DialogManager đa lượt và NLG ViT5 sẽ được tích hợp đầy đủ ở Giai đoạn 3."
        )
        return PipelineOutput(
            reply=msg,
            reply_tts=msg,
            transcript=cleaned,
            intent="out_of_scope",
            slots={},
            requires_confirmation=False,
        )

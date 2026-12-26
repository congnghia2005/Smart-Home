"""Định nghĩa chuẩn 20 Intents và 17 nhãn BIO Slots cho hệ thống NLU Nhà Thông Minh Tiếng Việt.

QUY TẮC BẤT KHẢ XÂM PHẠM:
- Thuộc package agent/ -> TUYỆT ĐỐI KHÔNG import bất kỳ module nào từ backend/.
- Khớp 100% tên 4 phòng & 12 thiết bị trong docs/CONTRACT.md và 4 luật ngữ cảnh trong docs/DM_RULES.md.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# =====================================================================
# DANH SÁCH ĐÚNG 20 INTENTS CHUẨN HỆ THỐNG
# =====================================================================
INTENT_LABELS: List[str] = [
    "turn_on_light",        # 0: Bật đèn (id 1..4)
    "turn_off_light",       # 1: Tắt đèn (id 1..4)
    "turn_on_fan",          # 2: Bật quạt (id 5..8, gồm cả quạt thông gió)
    "turn_off_fan",         # 3: Tắt quạt (id 5..8)
    "set_fan_speed",        # 4: Chỉnh mức tốc độ quạt 0..3
    "lock_door",            # 5: Khóa Cửa Chính (id=11)
    "unlock_door",          # 6: Mở khóa Cửa Chính (id=11 -> bắt buộc hỏi VOICE_DOOR_PIN)
    "control_auto_mode",    # 7: Bật/tắt chế độ tự động (auto/light, auto/fan, auto/all)
    "control_bulk",         # 8: Điều khiển hàng loạt nhiều thiết bị / theo phòng / toàn nhà
    "query_device_status",  # 9: Hỏi trạng thái đèn, quạt, cửa chính, chế độ auto
    "query_sensor",         # 10: Hỏi nhiệt độ, độ ẩm (DHT11 id=9), ánh sáng sân vườn (LDR id=10)
    "set_schedule",         # 11: Đặt hoặc hủy lịch hẹn giờ thiết bị
    "query_schedule",       # 12: Hỏi danh sách lịch hẹn giờ đang cài
    "set_alarm",            # 13: Đặt hoặc tắt/hủy báo thức (Loa id=12 + Đèn Phòng Ngủ id=2)
    "query_alarm",          # 14: Hỏi danh sách báo thức đang cài
    "context_hot",          # 15: Ngữ cảnh nóng -> bật quạt phòng hiện tại/phòng khách speed=2
    "context_cold",         # 16: Ngữ cảnh lạnh -> tắt toàn bộ quạt đang chạy
    "context_dark",         # 17: Ngữ cảnh tối -> bật đèn phòng hiện tại/phòng khách
    "context_sleep",        # 18: Ngữ cảnh đi ngủ -> tắt đèn 1..4, quạt ngủ mức 1, khóa cửa 11
    "out_of_scope",         # 19: Câu ngoài phạm vi hệ thống Nhà Thông Minh
]

assert len(INTENT_LABELS) == 20, f"Phải có đúng 20 intents, hiện có {len(INTENT_LABELS)}"

INTENT_TO_ID: Dict[str, int] = {label: idx for idx, label in enumerate(INTENT_LABELS)}
ID_TO_INTENT: Dict[int, str] = {idx: label for idx, label in enumerate(INTENT_LABELS)}

# =====================================================================
# DANH SÁCH 17 NHÃN BIO SLOTS CHUẨN IOB2 (Tương thích seqeval)
# =====================================================================
SLOT_TYPES: List[str] = [
    "device",     # đèn, quạt, quạt thông gió, cửa chính, loa báo thức, cảm biến nhiệt độ...
    "room",       # phòng khách, phòng ngủ, nhà bếp, bếp, sân vườn, sân
    "speed",      # mức 1, số 2, cấp 3, mạnh nhất, nhẹ...
    "state",      # bật, mở, tắt, đóng, khóa, hủy...
    "auto_type",  # tự động ánh sáng, tự động đèn, tự động quạt, chế độ tự động...
    "time",       # 6 giờ 30, 22 giờ tối, 15 phút nữa, 7 giờ sáng...
    "repeat",     # một lần, hàng ngày, mỗi ngày, thứ hai đến thứ sáu, ngày thường...
    "label",      # dậy đi học, đi làm, tập thể dục...
]

BIO_SLOT_LABELS: List[str] = ["O"]
for _slot in SLOT_TYPES:
    BIO_SLOT_LABELS.append(f"B-{_slot}")
    BIO_SLOT_LABELS.append(f"I-{_slot}")

SLOT_TO_ID: Dict[str, int] = {tag: idx for idx, tag in enumerate(BIO_SLOT_LABELS)}
ID_TO_SLOT: Dict[int, str] = {idx: tag for idx, tag in enumerate(BIO_SLOT_LABELS)}


def validate_bio_sequence(tokens: List[str], bio_tags: List[str]) -> Tuple[bool, str]:
    """Kiểm tra tính hợp lệ nghiêm ngặt của chuỗi nhãn IOB2 cho một câu đã tách từ."""
    if not tokens:
        return False, "Danh sách tokens rỗng."
    if len(tokens) != len(bio_tags):
        return False, f"Số lượng tokens ({len(tokens)}) != số lượng bio_tags ({len(bio_tags)})."

    prev_type: str | None = None
    for idx, tag in enumerate(bio_tags):
        if tag not in SLOT_TO_ID:
            return False, f"Nhãn BIO không tồn tại ở vị trí {idx}: '{tag}'."
        if tag == "O":
            prev_type = None
        elif tag.startswith("B-"):
            prev_type = tag[2:]
        elif tag.startswith("I-"):
            curr_type = tag[2:]
            if prev_type != curr_type:
                return (
                    False,
                    f"Lỗi chuyển tiếp IOB2 ở vị trí {idx} (token='{tokens[idx]}'): "
                    f"nhãn '{tag}' đứng sau '{bio_tags[idx - 1] if idx > 0 else 'START'}'.",
                )
    return True, "OK"


def extract_slots_dict(tokens: List[str], bio_tags: List[str]) -> Dict[str, str]:
    """Trích xuất từ điển {slot_type: 'giá trị ghép'} từ danh sách tokens và bio_tags."""
    slots: Dict[str, str] = {}
    curr_type: str | None = None
    curr_words: List[str] = []

    def _flush() -> None:
        nonlocal curr_type, curr_words
        if curr_type and curr_words:
            val = " ".join(curr_words)
            if curr_type not in slots:
                slots[curr_type] = val
        curr_type = None
        curr_words = []

    for token, tag in zip(tokens, bio_tags):
        if tag == "O":
            _flush()
        elif tag.startswith("B-"):
            _flush()
            curr_type = tag[2:]
            curr_words = [token]
        elif tag.startswith("I-"):
            slot_name = tag[2:]
            if curr_type == slot_name:
                curr_words.append(token)
            else:
                _flush()
                curr_type = slot_name
                curr_words = [token]
    _flush()
    return slots

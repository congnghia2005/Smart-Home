"""Xây dựng Dataset NLU Tiếng Việt chống rò rỉ khung câu (GroupShuffleSplit theo template_id).

Cách chạy từ thư mục gốc dự án:
    python -m agent.training.nlu.build_dataset

Quy tắc khoa học:
- Mọi câu sinh ra từ cùng một khung cấu trúc gắn chung một `template_id`.
- Dùng `GroupShuffleSplit` theo `template_id` (tách tầng theo từng intent) để chia 70% train / 15% val / 15% test.
- Tuyệt đối 0% trùng câu và 0% trùng `template_id` giữa train.jsonl, val.jsonl và test.jsonl.
- Không đụng chạm vào `test_human.jsonl` (tập câu tự nhiên độc lập 100%).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Dict, Iterable, List, Set, Tuple

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from agent.nlu_labels import INTENT_LABELS, validate_bio_sequence

DATA_DIR = Path(__file__).resolve().parent / "data"
SPAN_PATTERN = re.compile(r"\[([^|\]]+)\|([a-z_]+)\]")
RANDOM_SEED = 42


def parse_annotated_utterance(markup: str) -> Tuple[str, List[str], List[str]]:
    """Chuyển chuỗi gán nhãn inline '[bật|state] [đèn|device] [phòng khách|room]' -> (text, tokens, bio_tags)."""
    normalized_ws = re.sub(r"\s+", " ", markup.strip())
    tokens: List[str] = []
    bio_tags: List[str] = []

    cursor = 0
    for match in SPAN_PATTERN.finditer(normalized_ws):
        before = normalized_ws[cursor : match.start()].strip()
        if before:
            for word in before.split():
                tokens.append(word)
                bio_tags.append("O")

        phrase = match.group(1).strip()
        slot_type = match.group(2).strip()
        phrase_words = phrase.split()
        for idx, word in enumerate(phrase_words):
            tokens.append(word)
            bio_tags.append(f"B-{slot_type}" if idx == 0 else f"I-{slot_type}")

        cursor = match.end()

    tail = normalized_ws[cursor:].strip()
    if tail:
        for word in tail.split():
            tokens.append(word)
            bio_tags.append("O")

    text = " ".join(tokens)
    ok, err = validate_bio_sequence(tokens, bio_tags)
    if not ok:
        raise ValueError(f"Lỗi gán nhãn BIO ở mẫu '{markup}': {err}")
    return text, tokens, bio_tags


# =====================================================================
# TỪ VỰNG THỰC THỂ KHỚP 100% docs/CONTRACT.md
# =====================================================================
LIGHT_ROOMS = ["phòng khách", "phòng ngủ", "nhà bếp", "bếp", "sân vườn", "ngoài sân"]
FAN_ROOMS = ["phòng khách", "phòng ngủ", "nhà bếp", "bếp"]
ALL_ROOMS = ["phòng khách", "phòng ngủ", "nhà bếp", "sân vườn"]

LIGHT_SYNONYMS = ["đèn", "bóng đèn", "đèn điện"]
FAN_SYNONYMS = ["quạt", "quạt máy", "quạt thông gió"]
DOOR_SYNONYMS = ["cửa chính", "khóa cửa chính", "cửa ra vào", "cửa nhà"]

SPEED_PHRASES = ["mức 1", "mức 2", "mức 3", "số 1", "số 2", "số 3", "cấp 1", "cấp 2", "cấp 3", "mức 0", "nhẹ", "mạnh"]
TIME_POINTS = [
    "6 giờ sáng",
    "6 giờ 30",
    "7 giờ sáng",
    "12 giờ trưa",
    "18 giờ 30",
    "21 giờ",
    "22 giờ tối",
    "23 giờ đêm",
    "15 phút nữa",
    "30 phút nữa",
    "1 tiếng nữa",
]
ALARM_TIMES = [
    "5 giờ 30",
    "6 giờ sáng",
    "6 giờ 15",
    "6 giờ 30",
    "6 giờ 45",
    "7 giờ sáng",
    "7 giờ 30",
    "8 giờ sáng",
    "13 giờ 30",
    "5 giờ chiều",
]
ALARM_REPEATS = [
    "một lần",
    "hàng ngày",
    "mỗi ngày",
    "thứ hai đến thứ sáu",
    "các ngày trong tuần",
    "ngày thường",
]
ALARM_LABELS = [
    "dậy đi học",
    "đi làm",
    "tập thể dục",
    "ôn bài khóa luận",
    "uống thuốc",
    "họp nhóm",
]
AUTO_LIGHT_PHRASES = ["tự động ánh sáng", "tự động đèn", "đèn tự động", "auto đèn"]
AUTO_FAN_PHRASES = ["tự động quạt", "quạt tự động", "auto quạt", "tự động nhiệt độ"]
AUTO_ALL_PHRASES = ["chế độ tự động", "tất cả chế độ tự động", "auto toàn nhà"]


def _expand_templates_for_intent() -> List[Dict[str, object]]:
    """Sinh các nhóm mẫu gắn chặt template_id cho 19 intents trong phạm vi + 180 mẫu out_of_scope."""
    records: List[Dict[str, object]] = []
    seen_texts: Set[str] = set()

    def add_record(intent: str, template_id: str, markup: str) -> None:
        text, tokens, bio_tags = parse_annotated_utterance(markup)
        norm_key = text.lower().strip()
        if norm_key in seen_texts:
            return
        seen_texts.add(norm_key)
        records.append(
            {
                "text": text,
                "tokens": tokens,
                "bio_tags": bio_tags,
                "intent": intent,
                "template_id": template_id,
            }
        )

    # -----------------------------------------------------------------
    # 1. turn_on_light (14 templates: cả có phòng lẫn thiếu phòng cho waiting_room)
    # -----------------------------------------------------------------
    on_light_room_tpls = [
        "[bật|state] [{dev}|device] [{room}|room]",
        "làm ơn [bật|state] [{dev}|device] ở [{room}|room] lên",
        "[mở|state] [{dev}|device] [{room}|room] giúp mình nhé",
        "cho mình [bật|state] [{dev}|device] bên [{room}|room]",
        "ơi [bật|state] giùm [{dev}|device] chỗ [{room}|room] với",
        "[{room}|room] đang cần sáng hãy [bật|state] [{dev}|device] đi",
        "phiền bạn [mở|state] ngay [{dev}|device] tại [{room}|room]",
        "hãy [bật|state] sáng [{dev}|device] khu vực [{room}|room]",
        "giúp tôi [mở|state] sáng [{dev}|device] trong [{room}|room]",
        "[bật|state] hộ tôi cái [{dev}|device] ở [{room}|room] nha",
        "cần [bật|state] [{dev}|device] phía [{room}|room] ngay bây giờ",
        "[mở|state] điện [{dev}|device] của [{room}|room] lên đi",
    ]
    for idx, tpl in enumerate(on_light_room_tpls, start=1):
        tid = f"tpl_turn_on_light_{idx:02d}"
        for room in LIGHT_ROOMS:
            for dev in LIGHT_SYNONYMS[:2]:
                add_record("turn_on_light", tid, tpl.format(dev=dev, room=room))

    for dev in LIGHT_SYNONYMS:
        add_record("turn_on_light", "tpl_turn_on_light_13", f"[bật|state] [{dev}|device] lên giúp mình")
        add_record("turn_on_light", "tpl_turn_on_light_14", f"cho [mở|state] cái [{dev}|device] lên với")

    # -----------------------------------------------------------------
    # 2. turn_off_light (14 templates)
    # -----------------------------------------------------------------
    off_light_room_tpls = [
        "[tắt|state] [{dev}|device] [{room}|room]",
        "làm ơn [tắt|state] [{dev}|device] ở [{room}|room] đi",
        "[tắt|state] giùm mình [{dev}|device] bên [{room}|room] nhé",
        "nhớ [tắt|state] cái [{dev}|device] trong [{room}|room] nha",
        "không ai ở [{room}|room] đâu [tắt|state] [{dev}|device] giúp tôi",
        "phiền hệ thống [ngắt|state] [{dev}|device] tại [{room}|room]",
        "hãy [tắt|state] bớt [{dev}|device] khu [{room}|room] đi",
        "giúp mình [tắt|state] điện [{dev}|device] chỗ [{room}|room]",
        "ra khỏi [{room}|room] rồi [tắt|state] [{dev}|device] hộ cái",
        "cho [tắt|state] ngay [{dev}|device] phía [{room}|room]",
        "[tắt|state] luôn [{dev}|device] của [{room}|room] giùm nhé",
        "đừng để [{dev}|device] [{room}|room] sáng nữa [tắt|state] đi",
    ]
    for idx, tpl in enumerate(off_light_room_tpls, start=1):
        tid = f"tpl_turn_off_light_{idx:02d}"
        for room in LIGHT_ROOMS:
            for dev in LIGHT_SYNONYMS[:2]:
                add_record("turn_off_light", tid, tpl.format(dev=dev, room=room))

    for dev in LIGHT_SYNONYMS:
        add_record("turn_off_light", "tpl_turn_off_light_13", f"[tắt|state] cái [{dev}|device] đi giúp tôi")
        add_record("turn_off_light", "tpl_turn_off_light_14", f"làm ơn [tắt|state] [{dev}|device] hộ nhé")

    # -----------------------------------------------------------------
    # 3. turn_on_fan (14 templates: gồm quạt phòng & quạt thông gió bếp)
    # -----------------------------------------------------------------
    on_fan_tpls = [
        "[bật|state] [quạt|device] [{room}|room]",
        "làm ơn [mở|state] [quạt|device] ở [{room}|room] lên",
        "[bật|state] giùm mình cái [quạt máy|device] bên [{room}|room]",
        "cho [chạy|state] [quạt|device] trong [{room}|room] nhé",
        "giúp tôi [khởi động|state] [quạt|device] tại [{room}|room]",
        "ơi [mở|state] hộ [quạt|device] chỗ [{room}|room] cho thoáng",
        "hãy [bật|state] ngay [quạt máy|device] khu [{room}|room]",
        "[{room}|room] hơi bí hãy [bật|state] [quạt|device] lên đi",
        "phiền bạn [mở|state] [quạt|device] của [{room}|room] giúp nha",
        "[bật|state] cái [quạt|device] phía [{room}|room] lên hộ tôi",
    ]
    for idx, tpl in enumerate(on_fan_tpls, start=1):
        tid = f"tpl_turn_on_fan_{idx:02d}"
        for room in FAN_ROOMS:
            for fw in ["quạt", "quạt máy"]:
                add_record("turn_on_fan", tid, tpl.replace("[quạt|device]", f"[{fw}|device]").replace("[quạt máy|device]", f"[{fw}|device]").format(room=room))

    exhaust_on_tpls = [
        "[bật|state] [quạt thông gió|device] [{room}|room] lên cho đỡ mùi",
        "nấu ăn khói quá [mở|state] [quạt thông gió|device] ở [{room}|room] đi",
        "hút mùi dầu mỡ bằng cách [chạy|state] [quạt thông gió|device] dưới [{room}|room]",
        "kích hoạt [quạt thông gió|device] khu [{room}|room] thổi bớt khói nhé",
    ]
    for idx, tpl in enumerate(exhaust_on_tpls, start=11):
        tid = f"tpl_turn_on_fan_{idx:02d}"
        for room in ["nhà bếp", "bếp"]:
            add_record("turn_on_fan", tid, tpl.format(room=room))
        add_record("turn_on_fan", tid, tpl.replace(" [{room}|room]", "").replace(" ở [{room}|room]", "").replace(" dưới [{room}|room]", "").replace(" khu [{room}|room]", ""))

    for fan_w in FAN_SYNONYMS:
        add_record("turn_on_fan", "tpl_turn_on_fan_15", f"[bật|state] [{fan_w}|device] lên giùm mình")
        add_record("turn_on_fan", "tpl_turn_on_fan_16", f"cho [mở|state] [{fan_w}|device] quay đi")
        add_record("turn_on_fan", "tpl_turn_on_fan_17", f"bấm cho cây [{fan_w}|device] [quay|state] mát chút coi")
        add_record("turn_on_fan", "tpl_turn_on_fan_18", f"cho [{fan_w}|device] [hoạt động|state] tạo gió thoáng nha")

    # -----------------------------------------------------------------
    # 4. turn_off_fan (18 templates cân bằng)
    # -----------------------------------------------------------------
    off_fan_tpls = [
        "[tắt|state] [quạt|device] [{room}|room]",
        "làm ơn [tắt|state] cái [quạt|device] ở [{room}|room] đi",
        "[ngừng|state] [quạt máy|device] bên [{room}|room] giúp mình",
        "nhớ [tắt|state] [quạt|device] trong [{room}|room] nha",
        "hãy [tắt|state] hộ [quạt|device] tại [{room}|room] nhé",
        "giúp tôi [dừng|state] [quạt|device] chỗ [{room}|room]",
        "không cần gió ở [{room}|room] nữa [tắt|state] [quạt|device] đi",
        "phiền bạn [ngưng|state] ngay [quạt máy|device] của [{room}|room]",
        "[tắt|state] luôn [quạt|device] khu vực [{room}|room] giùm",
        "cho [nghỉ|state] cái [quạt|device] phía [{room}|room] hộ nhé",
    ]
    for idx, tpl in enumerate(off_fan_tpls, start=1):
        tid = f"tpl_turn_off_fan_{idx:02d}"
        for room in FAN_ROOMS:
            for fw in ["quạt", "quạt máy"]:
                add_record("turn_off_fan", tid, tpl.replace("[quạt|device]", f"[{fw}|device]").replace("[quạt máy|device]", f"[{fw}|device]").format(room=room))

    exhaust_off_tpls = [
        "hết mùi thức ăn rồi [tắt|state] [quạt thông gió|device] [{room}|room] đi",
        "làm ơn [tắt|state] [quạt thông gió|device] ở [{room}|room] giúp mình",
        "ồn tiếng gió quá [ngưng|state] [quạt thông gió|device] dưới [{room}|room] nha",
        "cho [dừng|state] cái [quạt thông gió|device] khu [{room}|room] được rồi",
    ]
    for idx, tpl in enumerate(exhaust_off_tpls, start=11):
        tid = f"tpl_turn_off_fan_{idx:02d}"
        for room in ["nhà bếp", "bếp"]:
            add_record("turn_off_fan", tid, tpl.format(room=room))
        add_record("turn_off_fan", tid, tpl.replace(" [{room}|room]", "").replace(" ở [{room}|room]", "").replace(" dưới [{room}|room]", "").replace(" khu [{room}|room]", ""))

    for fan_w in FAN_SYNONYMS:
        add_record("turn_off_fan", "tpl_turn_off_fan_15", f"[tắt|state] [{fan_w}|device] đi giúp mình")
        add_record("turn_off_fan", "tpl_turn_off_fan_16", f"cho [dừng|state] cái [{fan_w}|device] lại nhé")
        add_record("turn_off_fan", "tpl_turn_off_fan_17", f"[ngưng|state] không cho [{fan_w}|device] quay nữa")
        add_record("turn_off_fan", "tpl_turn_off_fan_18", f"rút điện [tắt|state] cây [{fan_w}|device] hộ cái")

    # -----------------------------------------------------------------
    # 5. set_fan_speed (14 templates)
    # -----------------------------------------------------------------
    speed_tpls = [
        "chỉnh [quạt|device] [{room}|room] lên [{spd}|speed]",
        "đặt tốc độ [quạt|device] ở [{room}|room] [{spd}|speed] nhé",
        "cho [quạt|device] [{room}|room] chạy [{spd}|speed] giúp mình",
        "đổi [quạt máy|device] bên [{room}|room] sang [{spd}|speed]",
        "[bật|state] [quạt|device] trong [{room}|room] ở [{spd}|speed]",
        "hạ hoặc tăng [quạt|device] tại [{room}|room] về [{spd}|speed]",
        "vặn [quạt|device] chỗ [{room}|room] qua [{spd}|speed] giùm",
        "điều chỉnh [quạt|device] của [{room}|room] thành [{spd}|speed]",
        "phiền bạn đặt [quạt|device] khu [{room}|room] [{spd}|speed] nha",
        "hãy để [quạt máy|device] phía [{room}|room] chạy [{spd}|speed]",
    ]
    for idx, tpl in enumerate(speed_tpls, start=1):
        tid = f"tpl_set_fan_speed_{idx:02d}"
        for room in FAN_ROOMS[:3]:
            for spd in SPEED_PHRASES[:6]:
                add_record("set_fan_speed", tid, tpl.format(room=room, spd=spd))

    for spd in ["mức 1", "mức 2", "mức 3", "số 2", "số 3"]:
        add_record("set_fan_speed", "tpl_set_fan_speed_11", f"chỉnh [quạt thông gió|device] [nhà bếp|room] lên [{spd}|speed]")
        add_record("set_fan_speed", "tpl_set_fan_speed_12", f"cho [quạt thông gió|device] chạy [{spd}|speed] nhé")
        add_record("set_fan_speed", "tpl_set_fan_speed_13", f"chỉnh [quạt|device] sang [{spd}|speed] giúp tôi")
        add_record("set_fan_speed", "tpl_set_fan_speed_14", f"tăng tốc độ [quạt|device] lên [{spd}|speed] đi")

    # -----------------------------------------------------------------
    # 6. lock_door (22 templates cân bằng)
    # -----------------------------------------------------------------
    lock_tpls = [
        "[khóa|state] [{door}|device] lại ngay",
        "làm ơn [khóa|state] [{door}|device] giúp mình nhé",
        "[đóng|state] chốt [{door}|device] cẩn thận giùm tôi",
        "nhớ [khóa|state] chặt [{door}|device] nha",
        "hãy [khóa|state] an toàn cho [{door}|device]",
        "phiền hệ thống [khóa|state] [{door}|device] ở [phòng khách|room] lại",
        "giúp mình [bấm khóa|state] [{door}|device] ngay bây giờ",
        "ra ngoài rồi [khóa|state] [{door}|device] lại hộ cái",
        "cho [khóa|state] ngay [{door}|device] phía trước nhé",
        "đảm bảo [{door}|device] được [khóa|state] kín ngay đi",
        "[đóng khóa|state] [{door}|device] cho an tâm nào",
        "kích hoạt chế độ [khóa|state] trên [{door}|device]",
        "ơi [khóa|state] cái [{door}|device] giùm mình với",
        "thực hiện lệnh [khóa|state] [{door}|device] lập tức",
        "sập chốt [khóa|state] cứng cánh [{door}|device] lại đi",
        "gài chốt an ninh [khóa|state] ổ [{door}|device] ngay",
        "chốt chặt [khóa|state] [{door}|device] mặt tiền kẻo trộm",
        "quay chốt servo sang vị trí [khóa|state] cho [{door}|device]",
        "cả nhà đi vắng hết hãy [khóa|state] cứng [{door}|device]",
        "đêm khuya rồi đóng sập và [khóa|state] [{door}|device] nhé",
        "đừng để cửa hờ hãy [bấm khóa|state] [{door}|device] liền",
        "bảo vệ an ninh bằng cách [khóa|state] kín [{door}|device]",
    ]
    door_variants = DOOR_SYNONYMS + ["cửa trước", "ổ khóa cửa"]
    for idx, tpl in enumerate(lock_tpls, start=1):
        tid = f"tpl_lock_door_{idx:02d}"
        for door in door_variants:
            add_record("lock_door", tid, tpl.format(door=door))

    # -----------------------------------------------------------------
    # 7. unlock_door (22 templates cân bằng)
    # -----------------------------------------------------------------
    unlock_tpls = [
        "[mở khóa|state] [{door}|device] giúp mình",
        "làm ơn [mở|state] [{door}|device] ra nhé",
        "cho tôi [mở khóa|state] [{door}|device] để vào nhà",
        "ơi [mở|state] chốt [{door}|device] giùm với",
        "phiền bạn [mở khóa|state] [{door}|device] ở [phòng khách|room]",
        "hãy [mở|state] cái [{door}|device] phía trước ra đi",
        "mình về tới nhà rồi [mở khóa|state] [{door}|device] nha",
        "giúp tôi [rút chốt|state] [{door}|device] ngay nhé",
        "cần [mở khóa|state] [{door}|device] cho khách vào",
        "cho phép [mở|state] [{door}|device] ngay bây giờ",
        "yêu cầu [mở khóa|state] an ninh [{door}|device]",
        "bạn ơi [mở|state] rộng [{door}|device] ra hộ mình",
        "thực hiện [mở khóa|state] trên [{door}|device] giùm",
        "[mở|state] ngay [{door}|device] ngoài mặt tiền nhé",
        "nhả chốt khóa để [mở|state] cánh [{door}|device] đón người nhà",
        "gỡ khóa an ninh [mở khóa|state] [{door}|device] cho mình vô",
        "đứng trước hiên rồi hỗ trợ [mở khóa|state] [{door}|device] nhé",
        "xác thực mã pin để [mở khóa|state] [{door}|device] vào sảnh",
        "tay đang bận xách đồ [mở|state] chốt [{door}|device] hộ cái",
        "quên chìa khóa rồi cho [mở khóa|state] [{door}|device] bằng giọng nói",
        "người giao hàng tới cổng hãy [mở|state] [{door}|device] ra",
        "kéo chốt mở cánh [{door}|device] ở sảnh [phòng khách|room] nha",
    ]
    for idx, tpl in enumerate(unlock_tpls, start=1):
        tid = f"tpl_unlock_door_{idx:02d}"
        for door in door_variants:
            add_record("unlock_door", tid, tpl.format(door=door))

    # -----------------------------------------------------------------
    # 8. control_auto_mode (14 templates)
    # -----------------------------------------------------------------
    auto_on_tpls = [
        "[bật|state] [{atype}|auto_type] lên giúp mình",
        "kích hoạt [{atype}|auto_type] đi nhé",
        "cho phép [{atype}|auto_type] [hoạt động|state] nha",
        "làm ơn [mở|state] tính năng [{atype}|auto_type]",
        "hãy chuyển sang [{atype}|auto_type] tự vận hành",
        "phiền hệ thống [bật|state] ngay [{atype}|auto_type] cho nhà",
        "giúp tôi [khởi động|state] [{atype}|auto_type] nhé",
    ]
    auto_off_tpls = [
        "[tắt|state] [{atype}|auto_type] đi giúp mình",
        "ngừng sử dụng [{atype}|auto_type] ngay nhé",
        "làm ơn [vô hiệu hóa|state] [{atype}|auto_type] nha",
        "cho [dừng|state] tính năng [{atype}|auto_type] lại",
        "không dùng [{atype}|auto_type] nữa hãy [tắt|state] đi",
        "phiền bạn [hủy|state] chế độ [{atype}|auto_type] giùm",
        "giúp mình [tắt|state] bỏ [{atype}|auto_type] để chỉnh tay",
    ]
    all_auto_phrases = AUTO_LIGHT_PHRASES + AUTO_FAN_PHRASES + AUTO_ALL_PHRASES
    for idx, tpl in enumerate(auto_on_tpls, start=1):
        tid = f"tpl_control_auto_mode_{idx:02d}"
        for ap in all_auto_phrases:
            add_record("control_auto_mode", tid, tpl.format(atype=ap))
    for idx, tpl in enumerate(auto_off_tpls, start=8):
        tid = f"tpl_control_auto_mode_{idx:02d}"
        for ap in all_auto_phrases:
            add_record("control_auto_mode", tid, tpl.format(atype=ap))

    # -----------------------------------------------------------------
    # 9. control_bulk (20 templates cân bằng)
    # -----------------------------------------------------------------
    bulk_devs_list = ["đèn", "bóng đèn", "đèn điện", "quạt", "quạt máy", "thiết bị"]
    bulk_tpls = [
        "[tắt|state] hết tất cả [{dev}|device] trong nhà đi",
        "làm ơn [bật|state] toàn bộ [{dev}|device] ở cả bốn phòng lên",
        "[tắt|state] sạch mọi [{dev}|device] đang chạy giúp mình",
        "cho [tắt|state] đồng loạt các [{dev}|device] khắp nhà nhé",
        "hãy [bật|state] hết [{dev}|device] của toàn bộ ngôi nhà",
        "ra khỏi nhà rồi [tắt|state] toàn bộ [{dev}|device] giùm tôi",
        "phiền bạn [ngắt|state] tất cả [{dev}|device] ở mọi phòng nha",
        "[mở|state] sáng hoặc chạy toàn bộ hệ thống [{dev}|device] cả nhà lên",
        "đi vắng dài ngày nên [tắt|state] sạch toàn bộ [{dev}|device] bốn phòng",
        "bấm [mở|state] tất tần tật mọi [{dev}|device] từ trong ra ngoài",
        "hãy [ngắt|state] gọn một lượt toàn bộ [{dev}|device] đang mở điện",
        "cho tất cả [{dev}|device] khắp các phòng cùng [bật|state] lên nào",
    ]
    for idx, tpl in enumerate(bulk_tpls, start=1):
        tid = f"tpl_control_bulk_{idx:02d}"
        for dev in bulk_devs_list:
            add_record("control_bulk", tid, tpl.format(dev=dev))

    bulk_room_tpls = [
        "[tắt|state] hết mọi [thiết bị|device] ở [{room}|room] đi",
        "làm ơn [tắt|state] cả đèn lẫn quạt bên [{room}|room] nhé",
        "[bật|state] tất cả [thiết bị|device] trong [{room}|room] lên",
        "cho [ngắt|state] toàn bộ đèn và quạt tại [{room}|room] giùm",
        "dọn xong [{room}|room] rồi [tắt|state] hết [thiết bị|device] khu đó nha",
        "hãy [mở|state] đồng loạt đèn quạt ở [{room}|room] giúp tôi",
        "không còn ai ở [{room}|room] đâu [tắt|state] toàn bộ [thiết bị|device] khu ấy",
        "tổng vệ sinh nên [bật|state] hết cả đèn và quạt chỗ [{room}|room]",
    ]
    for idx, tpl in enumerate(bulk_room_tpls, start=13):
        tid = f"tpl_control_bulk_{idx:02d}"
        for room in LIGHT_ROOMS:
            add_record("control_bulk", tid, tpl.format(room=room))

    # -----------------------------------------------------------------
    # 10. query_device_status (14 templates)
    # -----------------------------------------------------------------
    q_dev_tpls = [
        "[{dev}|device] ở [{room}|room] đang bật hay tắt vậy",
        "kiểm tra giúp mình trạng thái [{dev}|device] bên [{room}|room]",
        "hiện tại [{dev}|device] [{room}|room] có đang chạy không",
        "cho hỏi [{dev}|device] trong [{room}|room] đã tắt chưa",
        "xem thử [{dev}|device] tại [{room}|room] đang mở hay đóng",
        "báo cáo tình trạng của [{dev}|device] chỗ [{room}|room] nhé",
        "[{dev}|device] phía [{room}|room] đang ở mức nào thế",
        "phiền bạn coi giùm [{dev}|device] khu [{room}|room] còn bật không",
    ]
    for idx, tpl in enumerate(q_dev_tpls, start=1):
        tid = f"tpl_query_device_status_{idx:02d}"
        for room in FAN_ROOMS:
            for dev in ["đèn", "quạt"]:
                add_record("query_device_status", tid, tpl.format(dev=dev, room=room))
        add_record("query_device_status", tid, tpl.format(dev="đèn", room="sân vườn"))

    door_auto_status_tpls = [
        ("kiểm tra xem [{door}|device] đã khóa an toàn chưa", DOOR_SYNONYMS, "device"),
        ("hiện giờ [{door}|device] đang khóa hay đang mở thế", DOOR_SYNONYMS, "device"),
        ("cho mình hỏi [{door}|device] có bị mở quên không", DOOR_SYNONYMS, "device"),
        ("[{atype}|auto_type] hiện đang bật hay tắt vậy bạn", all_auto_phrases[:6], "auto_type"),
        ("kiểm tra trạng thái của [{atype}|auto_type] giúp tôi nhé", all_auto_phrases[:6], "auto_type"),
        ("trong nhà hiện có những [thiết bị|device] nào đang bật thế", ["thiết bị"], "device"),
    ]
    for idx, (tpl, items, slot_kind) in enumerate(door_auto_status_tpls, start=9):
        tid = f"tpl_query_device_status_{idx:02d}"
        for it in items:
            if slot_kind == "device":
                add_record("query_device_status", tid, tpl.format(door=it))
            else:
                add_record("query_device_status", tid, tpl.format(atype=it))

    # -----------------------------------------------------------------
    # 11. query_sensor (20 templates cân bằng: nhiệt độ, độ ẩm id=9 & ánh sáng id=10)
    # -----------------------------------------------------------------
    q_sensor_room_tpls = [
        "nhiệt độ trong [{room}|room] bây giờ là bao nhiêu độ",
        "đo xem [độ ẩm|device] ở [{room}|room] đang bao nhiêu phần trăm",
        "báo cáo chỉ số [cảm biến nhiệt ẩm|device] tại [{room}|room] nhé",
        "không khí trong [{room}|room] có ẩm lắm không bao nhiêu phần trăm rồi",
        "cập nhật nhanh số đo [cảm biến|device] ở [{room}|room] cho mình",
        "con cảm biến dht11 tại [{room}|room] đang báo mấy độ c thế",
        "bây giờ bên [{room}|room] đang mát hay nóng bao nhiêu độ vậy",
        "kiểm tra phần trăm [độ ẩm|device] không khí khu [{room}|room] coi",
        "xem thông số [nhiệt độ|device] tại [{room}|room] hiện giờ giúp tôi",
        "trời nồm quá [độ ẩm|device] trong [{room}|room] lên mức mấy rồi",
    ]
    for idx, tpl in enumerate(q_sensor_room_tpls, start=1):
        tid = f"tpl_query_sensor_{idx:02d}"
        for room in LIGHT_ROOMS:
            add_record("query_sensor", tid, tpl.format(room=room))

    q_sensor_light_tpls = [
        "kiểm tra giúp tôi [ánh sáng|device] ngoài [{yroom}|room] bao nhiêu phần trăm",
        "ngoài [{yroom}|room] bây giờ đang sáng hay tối độ sáng bao nhiêu",
        "đọc giá trị [cảm biến ánh sáng|device] ở [{yroom}|room] giùm mình",
        "cho biết mức [ánh sáng|device] tự nhiên khu vực [{yroom}|room] lúc này",
        "hiện giờ trời ngoài [{yroom}|room] độ rọi phần trăm là bao nhiêu",
        "quang trở chỗ [{yroom}|room] đang đo chỉ số [ánh sáng|device] cao hay thấp",
        "nắng ngoài [{yroom}|room] gắt không phần trăm [ánh sáng|device] bao nhiêu rồi",
        "xem thông số [cảm biến ánh sáng|device] khu [{yroom}|room] ngay lúc này",
    ]
    yard_syns = ["sân vườn", "ngoài sân", "sân trước", "hiên sân"]
    for idx, tpl in enumerate(q_sensor_light_tpls, start=11):
        tid = f"tpl_query_sensor_{idx:02d}"
        for yr in yard_syns:
            add_record("query_sensor", tid, tpl.format(yroom=yr))

    q_sensor_general = [
        ("cho mình hỏi [{sdev}|device] hiện tại trong nhà là bao nhiêu", ["nhiệt độ", "độ ẩm", "nhiệt độ và độ ẩm", "ánh sáng", "cảm biến"]),
        ("đọc nhanh số đo mới nhất của [{sdev}|device] kèm thời tiết bên ngoài", ["nhiệt độ", "độ ẩm", "hai cảm biến", "cảm biến nhiệt ẩm"]),
    ]
    for idx, (tpl, sdevs) in enumerate(q_sensor_general, start=19):
        tid = f"tpl_query_sensor_{idx:02d}"
        for sd in sdevs:
            add_record("query_sensor", tid, tpl.format(sdev=sd))

    # -----------------------------------------------------------------
    # 12. set_schedule (14 templates: đặt hẹn giờ & hủy hẹn giờ)
    # -----------------------------------------------------------------
    sched_tpls = [
        "hẹn [{tm}|time] [tắt|state] [{dev}|device] [{room}|room] nhé",
        "đặt lịch lúc [{tm}|time] tự động [bật|state] [{dev}|device] ở [{room}|room]",
        "cài hẹn giờ [{tm}|time] sẽ [tắt|state] [{dev}|device] bên [{room}|room] giúp mình",
        "nhớ đúng [{tm}|time] thì [mở|state] [{dev}|device] tại [{room}|room] nha",
        "lên lịch [{tm}|time] [khóa|state] [cửa chính|device] tự động giùm tôi",
        "sau khoảng [{tm}|time] hãy [tắt|state] [{dev}|device] trong [{room}|room]",
        "phiền bạn hẹn [{tm}|time] [bật|state] [{dev}|device] khu [{room}|room]",
        "thiết lập hẹn giờ vào [{tm}|time] để [ngắt|state] [{dev}|device] [{room}|room]",
        "canh đúng [{tm}|time] [tắt|state] cái [{dev}|device] chỗ [{room}|room] hộ nhé",
        "tạo lịch hẹn lúc [{tm}|time] cho [{dev}|device] [{room}|room] chuyển sang [bật|state]",
    ]
    for idx, tpl in enumerate(sched_tpls, start=1):
        tid = f"tpl_set_schedule_{idx:02d}"
        for tm in TIME_POINTS[:5]:
            if "cửa chính" in tpl:
                add_record("set_schedule", tid, tpl.format(tm=tm))
            else:
                for room, dev in [("phòng khách", "đèn"), ("phòng ngủ", "quạt"), ("sân vườn", "đèn")]:
                    add_record("set_schedule", tid, tpl.format(tm=tm, dev=dev, room=room))

    cancel_sched_tpls = [
        "[hủy|state] lịch hẹn giờ của [{dev}|device] [{room}|room] đi",
        "xóa bỏ hẹn giờ [tắt|state] [{dev}|device] ở [{room}|room] giúp mình",
        "không cần hẹn giờ cho [{dev}|device] bên [{room}|room] nữa [hủy|state] nhé",
        "làm ơn [xóa|state] hết các lịch hẹn giờ điều khiển [{dev}|device] nha",
    ]
    for idx, tpl in enumerate(cancel_sched_tpls, start=11):
        tid = f"tpl_set_schedule_{idx:02d}"
        for room in ALL_ROOMS[:3]:
            for dev in ["đèn", "quạt"]:
                add_record("set_schedule", tid, tpl.format(dev=dev, room=room))

    # -----------------------------------------------------------------
    # 13. query_schedule (18 templates cân bằng)
    # -----------------------------------------------------------------
    q_sched_dev_room_tpls = [
        "tối nay [{dev}|device] ở [{room}|room] có được hẹn giờ tắt chưa",
        "kiểm tra xem [{dev}|device] bên [{room}|room] có lịch hẹn tự động nào không",
        "cái [{dev}|device] dưới [{room}|room] lát khuya có hẹn giờ chạy chưa vậy",
        "tra cứu giúp mình lịch hẹn bật tắt của [{dev}|device] chỗ [{room}|room]",
        "xem lại các mốc hẹn giờ đã cài cho [{dev}|device] tại [{room}|room] nhé",
        "hiện có lệnh hẹn giờ nào gắn với [{dev}|device] khu [{room}|room] không",
    ]
    sched_pairs = [
        ("đèn", "phòng khách"),
        ("đèn", "phòng ngủ"),
        ("đèn", "sân vườn"),
        ("quạt", "phòng khách"),
        ("quạt", "phòng ngủ"),
        ("quạt thông gió", "nhà bếp"),
    ]
    for idx, tpl in enumerate(q_sched_dev_room_tpls, start=1):
        tid = f"tpl_query_schedule_{idx:02d}"
        for dev, room in sched_pairs:
            add_record("query_schedule", tid, tpl.format(dev=dev, room=room))

    q_sched_dev_tpls = [
        "hiện tại đang có lịch hẹn giờ nào cho [{dev}|device] không",
        "đọc danh sách hẹn giờ điều khiển [{dev}|device] sắp kích hoạt đi",
        "kiểm tra hộ tôi lịch hẹn tự động của [{dev}|device] tối nay có chưa",
        "liệt kê hết các lệnh hẹn giờ điều khiển [{dev}|device] đang xếp hàng chờ",
        "nãy mình hẹn mấy giờ cho [{dev}|device] ấy nhỉ xem lại hộ cái",
        "báo lại những mốc hẹn giờ sắp chạy của [{dev}|device] trong ngày nha",
    ]
    for idx, tpl in enumerate(q_sched_dev_tpls, start=7):
        tid = f"tpl_query_schedule_{idx:02d}"
        for dev in ["đèn", "bóng đèn", "quạt", "quạt thông gió", "cửa chính", "thiết bị"]:
            add_record("query_schedule", tid, tpl.format(dev=dev))

    q_sched_room_tpls = [
        "xem lại toàn bộ lịch hẹn tự động của [{room}|room] nhé",
        "bên [{room}|room] hiện có cài sẵn lịch hẹn bật mở gì không nha",
        "kiểm tra danh sách lịch hẹn giờ khu vực [{room}|room] còn cái nào không",
        "mở bảng theo dõi các lệnh hẹn giờ tại [{room}|room] cho tôi xem",
        "có bao nhiêu lịch hẹn giờ đang chờ thực thi ở [{room}|room] vậy",
        "tra giúp tôi các mốc hẹn giờ tự động sắp diễn ra ở [{room}|room]",
    ]
    for idx, tpl in enumerate(q_sched_room_tpls, start=13):
        tid = f"tpl_query_schedule_{idx:02d}"
        for room in LIGHT_ROOMS:
            add_record("query_schedule", tid, tpl.format(room=room))

    # -----------------------------------------------------------------
    # 14. set_alarm (14 templates: đặt báo thức có giờ/lặp/nhãn + tắt/hủy còi báo thức)
    # -----------------------------------------------------------------
    alarm_tpls = [
        "đặt báo thức lúc [{tm}|time] [{rep}|repeat] nhắc [{lbl}|label]",
        "cài chuông báo thức [{tm}|time] để [{lbl}|label] nhé",
        "gọi mình dậy lúc [{tm}|time] chế độ [{rep}|repeat] nha",
        "tạo báo thức mới vào [{tm}|time] với nhãn [{lbl}|label]",
        "hẹn báo thức sáng mai [{tm}|time] giúp tôi [{lbl}|label]",
        "làm ơn đặt lịch báo thức [{tm}|time] lặp lại [{rep}|repeat]",
        "nhớ báo thức cho mình đúng [{tm}|time] để kịp [{lbl}|label]",
        "thiết lập chuông thức giấc [{tm}|time] áp dụng [{rep}|repeat] nhé",
        "bật hẹn chuông báo thức ở [phòng ngủ|room] lúc [{tm}|time]",
        "cài giúp tôi một báo thức lúc [{tm}|time] ghi chú là [{lbl}|label]",
    ]
    for idx, tpl in enumerate(alarm_tpls, start=1):
        tid = f"tpl_set_alarm_{idx:02d}"
        for tm in ALARM_TIMES[:4]:
            for rep in ALARM_REPEATS[:2]:
                for lbl in ALARM_LABELS[:2]:
                    add_record("set_alarm", tid, tpl.format(tm=tm, rep=rep, lbl=lbl))

    stop_alarm_tpls = [
        "[tắt|state] [loa báo thức|device] đang kêu đi ồn quá",
        "làm ơn [hủy|state] báo thức lúc [{tm}|time] sáng mai nhé",
        "cho [dừng|state] tiếng [còi báo thức|device] ở [phòng ngủ|room] ngay",
        "[xóa|state] bỏ chuông báo thức [{tm}|time] giúp mình nha",
    ]
    for idx, tpl in enumerate(stop_alarm_tpls, start=11):
        tid = f"tpl_set_alarm_{idx:02d}"
        if "{tm}" in tpl:
            for tm in ALARM_TIMES[4:8]:
                add_record("set_alarm", tid, tpl.format(tm=tm))
        else:
            add_record("set_alarm", tid, tpl)

    # -----------------------------------------------------------------
    # 15. query_alarm (18 templates cân bằng)
    # -----------------------------------------------------------------
    q_alarm_time_tpls = [
        "xem thử báo thức [{tm}|time] đã được bật chưa",
        "kiểm tra hộ xem có chuông báo thức nào vào [{tm}|time] không",
        "coi lại giùm mình đã cài báo thức lúc [{tm}|time] sáng mai chưa",
        "mình quên mất chuông báo thức mốc [{tm}|time] còn bật hay tắt rồi",
        "tra cứu xem lúc [{tm}|time] có cái báo thức nào sắp reo không",
        "báo thức đặt vào khung [{tm}|time] hiện còn hiệu lực không bạn",
    ]
    for idx, tpl in enumerate(q_alarm_time_tpls, start=1):
        tid = f"tpl_query_alarm_{idx:02d}"
        for tm in ALARM_TIMES[:6]:
            add_record("query_alarm", tid, tpl.format(tm=tm))

    q_alarm_rep_tpls = [
        "cho mình hỏi có báo thức nào lặp lại [{rep}|repeat] không",
        "kiểm tra các chuông báo thức chế độ [{rep}|repeat] còn đang mở không",
        "đọc danh sách báo thức áp dụng [{rep}|repeat] cho tôi nghe thử",
        "hiện có mấy cái báo thức cài lặp [{rep}|repeat] trên hệ thống vậy",
        "liệt kê những mốc báo thức chạy [{rep}|repeat] ở [phòng ngủ|room]",
        "xem lại lịch chuông thức giấc kiểu [{rep}|repeat] đã cài nhé",
    ]
    for idx, tpl in enumerate(q_alarm_rep_tpls, start=7):
        tid = f"tpl_query_alarm_{idx:02d}"
        for rep in ALARM_REPEATS:
            add_record("query_alarm", tid, tpl.format(rep=rep))

    q_alarm_lbl_tpls = [
        "tôi đã đặt báo thức để [{lbl}|label] vào sáng mai chưa nhỉ",
        "cái chuông báo thức nhắc [{lbl}|label] đang hẹn lúc mấy giờ thế",
        "kiểm tra lịch báo thức ghi nhãn [{lbl}|label] giúp mình với",
        "mấy giờ sáng mai chuông báo thức [{lbl}|label] sẽ kêu vậy",
        "đọc toàn bộ danh sách các mốc giờ báo thức bao gồm [{lbl}|label] đi",
        "coi giùm báo thức sớm nhất nhắc [{lbl}|label] là mấy giờ nha",
    ]
    for idx, tpl in enumerate(q_alarm_lbl_tpls, start=13):
        tid = f"tpl_query_alarm_{idx:02d}"
        for lbl in ALARM_LABELS:
            add_record("query_alarm", tid, tpl.format(lbl=lbl))

    # -----------------------------------------------------------------
    # 16. context_hot (20 templates cân bằng — theo docs/DM_RULES.md)
    # -----------------------------------------------------------------
    hot_room_tpls = [
        "sao trong [{room}|room] oi bức và hầm quá vậy",
        "ngồi ở [{room}|room] mà nóng hầm hập khó chịu ghê",
        "trong [{room}|room] bí hơi và nóng quá chừng",
        "hầm quá đi mất làm mát [{room}|room] giúp mình với",
        "ở bên [{room}|room] đang oi quá làm dịu bớt nhiệt đi",
        "không khí chỗ [{room}|room] ngột ngạt đứng gió nóng ghê",
        "nắng chiếu làm [{room}|room] nóng ran đổ mồ hôi luôn rồi",
        "ngồi làm việc tại [{room}|room] mà bức bối nóng chịu không thấu",
        "sao khu [{room}|room] hôm nay hầm hơi chẳng có tí gió mát nào",
        "vừa vào [{room}|room] thấy hơi nóng phả ra oi ả thật sự",
    ]
    for idx, tpl in enumerate(hot_room_tpls, start=1):
        tid = f"tpl_context_hot_{idx:02d}"
        for r in LIGHT_ROOMS[:5]:
            add_record("context_hot", tid, tpl.format(room=r))

    hot_general_variants = [
        ("tpl_context_hot_11", ["trời hôm nay nóng bức quá chịu không nổi", "trời trưa nay nóng nực quá chịu hết nổi", "thời tiết bữa nay nóng hầm hập quá chừng", "trời oi bức kiểu này nóng chịu sao thấu"]),
        ("tpl_context_hot_12", ["nóng chảy mồ hôi luôn rồi làm cho mát đi", "mồ hôi vã ra ướt áo rồi làm cho thoáng mát đi", "nóng đổ mồ hôi hột luôn giải nhiệt phòng giúp đi", "người đầm đìa mồ hôi vì nóng rồi cho mát chút đi"]),
        ("tpl_context_hot_13", ["không khí ngột ngạt nóng nực quá bạn ơi", "sao xung quanh bí bách ngột ngạt và nóng thế này", "căn phòng đứng gió bức bối oi ả quá đi", "cảm giác ngộp thở vì hơi nóng hầm hập trong phòng"]),
        ("tpl_context_hot_14", ["thời tiết trưa nay oi quá cho xin tí gió mát nào", "oi nồng khó chịu quá cho chút gió thổi mát coi", "trưa hè nóng rát mặt luôn cho không gian mát mẻ lên", "nóng muốn phát sốt luôn rồi làm sao cho mát đi"]),
        ("tpl_context_hot_15", ["người tôi đang nóng ran lên đây này", "cả người nóng bừng bức bối khó ngồi học quá", "nóng hầm cả lưng rồi cần gió mát ngay lúc này", "sao bữa nay nhiệt độ phòng tăng cao nóng ghê gớm"]),
    ]
    for tid, sents in hot_general_variants:
        for s in sents:
            add_record("context_hot", tid, s)

    # -----------------------------------------------------------------
    # 17. context_cold (20 templates cân bằng — theo docs/DM_RULES.md)
    # -----------------------------------------------------------------
    cold_room_tpls = [
        "ngồi trong [{room}|room] mà lạnh cóng tay chân luôn",
        "sao bên [{room}|room] gió lùa lạnh buốt thế này",
        "ở [{room}|room] đang lạnh lắm rồi làm ơn bớt gió lại",
        "chỗ [{room}|room] lạnh quá rồi đừng cho gió thổi nữa",
        "nằm tại [{room}|room] mà gió thốc vô người rét run cả mình",
        "nhiệt độ trong [{room}|room] xuống thấp lạnh nổi da gà rồi",
        "gió máy thổi ở [{room}|room] làm mình ớn lạnh quá đi",
        "không gian [{room}|room] đêm nay se lạnh buốt cả vai rồi",
        "đang ngồi ở [{room}|room] thấy rét cầm cập ngưng gió giùm",
        "sao khu [{room}|room] lạnh thế này dễ cảm lạnh mất thôi",
    ]
    for idx, tpl in enumerate(cold_room_tpls, start=1):
        tid = f"tpl_context_cold_{idx:02d}"
        for r in LIGHT_ROOMS[:5]:
            add_record("context_cold", tid, tpl.format(room=r))

    cold_general_variants = [
        ("tpl_context_cold_11", ["trời trở lạnh rồi rét run cả người", "mưa xuống làm trời trở rét run cầm cập luôn", "thời tiết tụt nhiệt lạnh buốt cả người rồi", "gió mùa về trời se sắt lạnh ghê gớm"]),
        ("tpl_context_cold_12", ["gió thổi lạnh quá tắt bớt gió đi giúp mình", "gió thốc lạnh quá đừng thổi gió mát nữa nha", "lạnh lắm rồi ngưng hết gió quạt trong nhà đi", "đừng để gió thổi vù vù nữa lạnh chịu không nổi"]),
        ("tpl_context_cold_13", ["đêm khuya lạnh sống lưng ghê ngưng gió giùm tôi", "khuya sương xuống lạnh buốt sống lưng quá bạn ơi", "nửa đêm rét cóng tay chân rồi dừng thổi mát nhé", "đắp mền rồi mà vẫn thấy lạnh run người luôn"]),
        ("tpl_context_cold_14", ["hơi bị nhiễm lạnh rồi giảm hết gió trong nhà đi", "hắt hơi sổ mũi vì lạnh rồi tắt gió hộ cái", "cảm thấy ớn lạnh đau đầu quá đừng thổi gió nữa", "lạnh nổi hết da gà lên rồi ngừng quạt mát đi"]),
        ("tpl_context_cold_15", ["rét cóng cả bàn tay không làm việc nổi nữa", "lạnh quéo cả chân tay rồi cho hết gió đi nhé", "sáng sớm nay không khí lạnh buốt thật sự luôn", "nhiệt độ thấp rét quá rồi không cần gió mát nữa đâu"]),
    ]
    for tid, sents in cold_general_variants:
        for s in sents:
            add_record("context_cold", tid, s)

    # -----------------------------------------------------------------
    # 18. context_dark (18 templates cân bằng — theo docs/DM_RULES.md)
    # -----------------------------------------------------------------
    dark_room_tpls = [
        "sao trong [{room}|room] tối thui thế này",
        "khu vực [{room}|room] thiếu ánh sáng tối mờ mờ khó nhìn quá",
        "bước vào [{room}|room] mà tối đen như mực vậy",
        "ngoài [{room}|room] tối sầm lại rồi làm cho sáng sủa lên nhé",
        "không gian ở [{room}|room] đang u tối quá thêm ánh sáng đi",
        "chỗ [{room}|room] tối om om chẳng nhìn rõ lối đi đâu cả",
        "tại [{room}|room] lờ mờ thiếu sáng đọc chữ không thấy gì",
        "mây đen kéo làm [{room}|room] sập tối mù mịt luôn rồi",
        "sao bên [{room}|room] chưa có ánh sáng tối mò nguy hiểm quá",
        "nhìn quanh [{room}|room] tối đen kịt dễ vấp đụng đồ đạc lắm",
    ]
    for idx, tpl in enumerate(dark_room_tpls, start=1):
        tid = f"tpl_context_dark_{idx:02d}"
        for r in LIGHT_ROOMS:
            add_record("context_dark", tid, tpl.format(room=r))

    dark_general_variants = [
        ("tpl_context_dark_11", ["tối om không nhìn thấy đường đi đâu cả", "tối mù tối mịt thế này bước đi dễ vấp ngã lắm", "xung quanh tối đen chẳng thấy đường sá gì hết", "tối như mực vậy ai nhìn thấy lối mà đi"]),
        ("tpl_context_dark_12", ["trời sập tối rồi chẳng thấy chữ để đọc sách nữa", "hoàng hôn tắt nắng làm căn phòng tối sầm lại rồi", "chiều muộn mặt trời lặn trong nhà tối hẳn đi", "nắng tắt hết rồi không gian chìm trong bóng tối"]),
        ("tpl_context_dark_13", ["chỗ này tối quá mình tìm đồ không thấy gì hết", "thiếu ánh sáng tối lờ mờ tìm quyển sách không ra", "mắt nhìn trong bóng tối mỏi quá cho phòng sáng lên đi", "sao xung quanh tối thui chưa có miếng ánh sáng nào"]),
        ("tpl_context_dark_14", ["hơi tối rồi đó cho căn phòng sáng lên chút nào", "tối quá chưa thắp điện hay sao mà chẳng thấy mặt ai", "căn phòng đang tối mò làm cho sáng sủa lên giúp nhé", "bóng tối bao trùm khó nhìn quá cho thêm ánh sáng đi"]),
    ]
    for tid, sents in dark_general_variants:
        for s in sents:
            add_record("context_dark", tid, s)

    # -----------------------------------------------------------------
    # 19. context_sleep (20 templates cân bằng — theo docs/DM_RULES.md)
    # -----------------------------------------------------------------
    sleep_groups = [
        ("tpl_context_sleep_01", ["thôi khuya rồi mình đi ngủ đây chúc ngủ ngon nhé", "đêm khuya lắm rồi mình lên giường đi ngủ đây", "muộn rồi mình đi ngủ trước nha chúc ngủ ngon", "khuya khoắt rồi đi ngủ thôi hẹn sáng mai nhé"]),
        ("tpl_context_sleep_02", ["bật chế độ đi ngủ cho cả nhà giúp tôi", "kích hoạt chế độ ngủ đêm cho toàn bộ ngôi nhà", "chuyển hệ thống nhà thông minh sang chế độ đi ngủ nhé", "mở kịch bản đi ngủ ban đêm cho gia đình mình"]),
        ("tpl_context_sleep_03", ["buồn ngủ ríu cả mắt rồi chuẩn bị lên giường ngủ thôi", "ngáp ngủ nãy giờ buồn ngủ quá lên giường nằm đây", "mắt díp lại vì buồn ngủ rồi đi khò một giấc thôi", "cơn buồn ngủ kéo tới rồi mình đi nằm nghỉ đêm đây"]),
        ("tpl_context_sleep_04", ["chuyển toàn bộ ngôi nhà sang trạng thái nghỉ đêm đi", "thiết lập trạng thái nghỉ ngơi ban đêm an toàn cho căn nhà", "đưa cả căn nhà về chế độ nghỉ đêm yên tĩnh nha", "cài đặt không gian nhà sang trạng thái ngủ tối đi"]),
        ("tpl_context_sleep_05", ["đến giờ đi ngủ rồi thu xếp tắt điện khóa cửa giúp mình", "tới giờ ngủ tối thường ngày rồi lo phần đèn quạt cửa nhé", "đúng giờ lên giường đi ngủ rồi tắt bớt điện khóa cửa nha", "đến lúc ngủ đêm rồi chuẩn bị đèn cửa an toàn giúp tôi"]),
        ("tpl_context_sleep_06", ["chúc hệ thống ngủ ngon nhé mình đi nghỉ đây", "chúc cả nhà ngủ ngon mình tắt máy đi ngủ đây", "chúc buổi tối ngủ ngon lành nhé mình chợp mắt đây", "ngủ ngon nha nhà thông minh mình kéo chăn đi ngủ đây"]),
        ("tpl_context_sleep_07", ["mệt cả ngày rồi giờ chỉ muốn chợp mắt ngủ một giấc tới sáng", "làm việc mỏi rã rời rồi lên giường đánh một giấc tới sáng thôi", "học bài xong mệt nhoài rồi đi ngủ lấy sức cho ngày mai", "kết thúc ngày dài rồi nằm ngủ một giấc thật sâu nào"]),
        ("tpl_context_sleep_08", ["chuẩn bị đi ngủ nào thiết lập phòng ngủ êm dịu giúp nhé", "sắp sửa đi ngủ rồi chỉnh nhà về chế độ ban đêm giùm", "lên buồng ngủ nghỉ đây bật ngữ cảnh giấc ngủ đêm nha", "vào phòng nằm ngủ đây hệ thống chuyển sang chế độ ngủ đi"]),
        ("tpl_context_sleep_09", ["cả nhà lên giường đi ngủ hết rồi đóng cửa tắt đèn thôi", "mọi người vô phòng ngủ cả rồi chuyển sang kịch bản ngủ đêm đi", "gia đình đi ngủ hết rồi tắt ánh sáng khóa cửa nghỉ đêm nhé", "không ai thức nữa đâu cả nhà đi ngủ rồi bật chế độ ngủ nha"]),
        ("tpl_context_sleep_10", ["khép lại ngày hôm nay thôi đi ngủ cho khỏe người", "nghỉ ngơi đi ngủ sớm cho đảm bảo sức khỏe thôi nào", "tắt điện đi ngủ dưỡng sức mai dậy sớm học bài", "thôi không thức khuya nữa mình đi ngủ ngay bây giờ đây"]),
        ("tpl_context_sleep_11", ["bật ngữ cảnh giấc ngủ ban đêm cho gia đình mình", "áp dụng cấu hình giấc ngủ đêm an toàn cho ngôi nhà", "chạy kịch bản tự động khi đi ngủ buổi tối giúp mình", "kích hoạt thiết lập ngủ ngon ban đêm ngay nhé"]),
        ("tpl_context_sleep_12", ["tới giờ nghỉ ngơi buổi tối rồi chuyển chế độ ngủ nha", "đã quá mười một giờ đêm rồi đi ngủ thôi hệ thống ơi", "nửa đêm rồi đi ngủ thôi chuyển nhà sang chế độ ngủ nhé", "đêm muộn rồi tắt sáng khóa chốt cho mình ngủ ngon nào"]),
        ("tpl_context_sleep_13", ["mình đi ngủ trước đây hệ thống lo phần đèn cửa giúp nhé", "lên giường đắp chăn đi ngủ đây giao đèn quạt cửa cho bạn nhé", "vào giấc ngủ tối đây chuẩn bị chế độ ngủ an toàn giùm tôi", "đi nằm ngủ nhé nhờ hệ thống tắt hết đèn và khóa cửa"]),
        ("tpl_context_sleep_14", ["tắt hết đèn thừa chỉnh quạt nhẹ khóa cửa để mình đi ngủ", "chuẩn bị không gian yên tĩnh tắt sáng cho mình ngủ đêm nhé", "mình muốn đi ngủ ngay bây giờ hãy bật chế độ ngủ đi", "cho ngôi nhà vào trạng thái đi ngủ ban đêm giúp mình"]),
    ]
    for tid, sents in sleep_groups:
        for s in sents:
            add_record("context_sleep", tid, s)

    # -----------------------------------------------------------------
    # 20. out_of_scope (180 câu thực tế đa lĩnh vực — mỗi câu 1 template_id độc lập)
    # -----------------------------------------------------------------
    oos_sentences = _build_180_realistic_oos_sentences()
    for idx, sentence in enumerate(oos_sentences, start=1):
        add_record("out_of_scope", f"tpl_oos_{idx:03d}", sentence)

    return records


def _build_180_realistic_oos_sentences() -> List[str]:
    """180 câu out_of_scope thực tế: thiết bị không có trong nhà, nhạc, TV, toán, tin tức, đời sống, câu nhiễu."""
    oos = [
        # Nhóm 1: Điều hòa / Máy lạnh (20 câu)
        "bật điều hòa phòng khách xuống 24 độ giúp mình",
        "tắt máy lạnh trong phòng ngủ đi tốn điện quá",
        "chỉnh điều hòa sang chế độ hút ẩm dry nhé",
        "tăng nhiệt độ máy lạnh lên 27 độ cho đỡ buốt",
        "máy lạnh phòng khách đang để bao nhiêu độ vậy",
        "bật chế độ làm lạnh nhanh turbo trên điều hòa đi",
        "hẹn giờ 3 giờ sáng tắt máy lạnh phòng ngủ nha",
        "đảo cánh gió điều hòa lên trên giúp tôi với",
        "mở điều hòa hai chiều sưởi ấm căn phòng đi",
        "kiểm tra xem máy lạnh Panasonic đã vệ sinh lưới lọc chưa",
        "giảm máy lạnh xuống 18 độ cho mát lạnh ngay lập tức",
        "tắt hết toàn bộ điều hòa các tầng trong biệt thự đi",
        "chuyển máy lạnh qua chế độ quạt gió tiết kiệm điện eco",
        "máy lạnh đang báo lỗi chớp đèn đỏ là bị sao thế",
        "bật điều hòa trung tâm ở phòng họp lên 25 độ",
        "cho máy lạnh phòng em bé chạy êm chế độ quiet nhé",
        "điều hòa nhà bếp có bật được không vậy bạn",
        "hạ thêm hai độ trên cục lạnh phòng ngủ giúp mình",
        "tắt cục nóng điều hòa ngoài ban công đi nha",
        "mở máy điều hòa không khí lọc bụi mịn pm2.5 lên",
        # Nhóm 2: Tivi / Nhạc / Giải trí (20 câu)
        "mở tivi phòng khách chuyển sang kênh vtv3 xem thời sự",
        "bật bài hát chúng ta của tương lai trên spotify nhé",
        "tăng âm lượng loa bluetooth lên mức 80 phần trăm đi",
        "tắt tivi sony trong phòng ngủ giúp mình với",
        "chuyển bài nhạc tiếp theo trong danh sách phát youtube",
        "mở netflix chiếu phim hành động mỹ mới nhất nha",
        "dừng phát nhạc tạm thời để mình nghe điện thoại chút",
        "bật karaoke bài nối vòng tay lớn trên màn hình tivi",
        "giảm nhỏ tiếng tivi xuống kẻo hàng xóm phàn nàn",
        "tìm video hướng dẫn lập trình python trên youtube cho tôi",
        "mở đài phát thanh vov giao thông nghe kẹt xe thế nào",
        "phát nhạc lofi chill không lời để ngồi học bài nhé",
        "tivi đang mở kênh gì mà nghe ồn ào thế nhỉ",
        "kết nối loa kẹo kéo với điện thoại của mình đi",
        "tua nhanh bộ phim đang chiếu tới phút thứ bốn mươi",
        "bật chế độ màn hình phản chiếu từ iphone lên tivi",
        "mở danh sách nhạc bolero trữ tình quê hương nghe chơi",
        "tắt đầu thu truyền hình cáp ở kệ phòng khách đi",
        "chuyển đầu vào hdmi 2 cho máy chơi game playstation nhé",
        "hát cho mình nghe một bài nhạc thiếu nhi vui nhộn đi",
        # Nhóm 3: Máy giặt / Tủ lạnh / Lò vi sóng / Thiết bị gia dụng khác (25 câu)
        "khởi động máy giặt chế độ giặt nhanh 30 phút nhé",
        "kiểm tra xem máy giặt lồng ngang đã vắt xong quần áo chưa",
        "bật máy sấy quần áo ở ngoài lô gia lên giúp tôi",
        "tủ lạnh ngăn đá hiện đang âm bao nhiêu độ thế",
        "hâm nóng hộp cơm trong lò vi sóng khoảng hai phút nha",
        "bật bếp từ bên trái lên mức công suất 1500 oắt",
        "nồi cơm điện đã nhảy sang nút giữ ấm chưa vậy",
        "mở bình nóng lạnh trong nhà tắm trước 15 phút để tắm",
        "tắt bình nước nóng phòng vệ sinh ngay kẻo quên nguy hiểm",
        "cho robot hút bụi chạy lau sàn khắp phòng khách đi",
        "gọi robot hút bụi quay về trạm sạc pin ngay nhé",
        "bật máy rửa bát chế độ rửa nước nóng diệt khuẩn",
        "máy lọc nước uống ở bếp còn đầy bình không bạn",
        "mở nồi chiên không dầu nướng gà 180 độ trong 20 phút",
        "kéo rèm cửa sổ phòng ngủ ra để đón nắng sáng nào",
        "đóng rèm vải phòng khách lại cho đỡ chói nắng chiều",
        "bật camera an ninh ngoài cổng xem ai đang bấm chuông",
        "xoay góc camera giám sát sang phía gara để xe nhé",
        "mở cửa cuốn gara ô tô lên cho mình đánh xe ra ngoài",
        "hạ cửa cuốn sắt xuống hết cỡ rồi khóa lại nha",
        "bật hệ thống vòi tưới cây tự động ngoài bãi cỏ đi",
        "tắt máy bơm nước lên bồn sân thượng giúp tôi",
        "bật máy lọc không khí bù ẩm ở góc phòng làm việc",
        "pha cho mình một ly cà phê espresso từ máy pha tự động",
        "kiểm tra lượng điện tiêu thụ của tủ lạnh tháng này bao nhiêu ký",
        # Nhóm 4: Toán học / Quy đổi / Tài chính (20 câu)
        "một trăm hai mươi lăm nhân với bốn mươi tám bằng bao nhiêu",
        "căn bậc hai của một nghìn không trăm hai mươi tư là mấy",
        "giải phương trình bậc hai x bình trừ 5x cộng 6 bằng 0",
        "đạo hàm của hàm số sin bình phương x tính như thế nào",
        "một trăm đô la mỹ hôm nay đổi được bao nhiêu tiền việt",
        "giá vàng miếng sjc sáng hôm nay tăng hay giảm vậy",
        "tính giúp mình tiền lãi gửi tiết kiệm 50 triệu trong 6 tháng",
        "ba dặm anh thì quy đổi ra được bao nhiêu ki lô mét",
        "lãi suất vay mua nhà ngân hàng hiện tại khoảng bao nhiêu phần trăm",
        "chỉ số chứng khoán vnindex phiên chiều nay đóng cửa bao nhiêu điểm",
        "giá đồng bitcoin hiện đang giao dịch ở mốc bao nhiêu đô",
        "tính tổng các số nguyên từ 1 đến 100 giúp tôi nhé",
        "hai mươi phần trăm của tám trăm năm mươi nghìn đồng là mấy",
        "giá xăng ron 95 kỳ điều chỉnh tuần này bao nhiêu một lít",
        "chia đều hóa đơn một triệu tám cho sáu người thì mỗi người đóng mấy",
        "diện tích hình tròn bán kính 7 xăng ti mét bằng bao nhiêu",
        "số pi lấy đến năm chữ số thập phân là số mấy",
        "tỷ giá yên nhật so với đồng việt nam hôm nay thế nào",
        "năm nhuận tiếp theo sau năm 2028 là năm nào vậy",
        "một gigabyte thì bằng chính xác bao nhiêu megabyte nhỉ",
        # Nhóm 5: Tin tức / Thể thao / Kiến thức chung (25 câu)
        "tối qua đội tuyển bóng đá việt nam đá thắng hay thua",
        "lịch thi đấu ngoại hạng anh cuối tuần này có trận nào hay",
        "thủ đô của đất nước đan mạch tên là thành phố gì",
        "ai là người phát minh ra bóng đèn sợi đốt đầu tiên trên thế giới",
        "khoảng cách từ trái đất lên mặt trăng dài bao nhiêu cây số",
        "dịch câu chúc bạn bảo vệ khóa luận thành công sang tiếng anh",
        "tổng thống đương nhiệm của nước pháp hiện nay là ai",
        "đỉnh núi cao nhất tại việt nam cao bao nhiêu mét",
        "sông mê kông chảy qua tổng cộng bao nhiêu quốc gia đông nam á",
        "điểm chuẩn ngành công nghệ thông tin năm ngoái lấy bao nhiêu điểm",
        "tin tức thời sự nổi bật nhất trong ngày hôm nay là gì",
        "kết quả xổ số kiến thiết miền nam chiều nay về số mấy",
        "bảng xếp hạng cúp c1 châu âu tuần này ra sao rồi",
        "cấu trúc dữ liệu cây nhị phân tìm kiếm hoạt động thế nào",
        "sự khác nhau giữa giao thức tcp và giao thức udp là gì",
        "ngôn ngữ lập trình kotlin ra đời vào năm nào vậy bạn",
        "hệ quản trị cơ sở dữ liệu sql server của hãng nào phát triển",
        "tốc độ ánh sáng trong chân không là bao nhiêu ki lô mét trên giây",
        "công thức hóa học của muối ăn thông thường viết thế nào",
        "tác giả của tác phẩm truyện kiều trong văn học việt nam là ai",
        "múi giờ của thành phố tokyo nhật bản lệch việt nam mấy tiếng",
        "dân số của thành phố hồ chí minh hiện khoảng bao nhiêu triệu người",
        "vi điều khiển esp32 có tích hợp sẵn bluetooth không nhỉ",
        "mô hình ngôn ngữ bert sử dụng kiến trúc encoder hay decoder",
        "tết nguyên đán năm sau rơi vào ngày mấy dương lịch vậy",
        # Nhóm 6: Đời sống / Đặt xe / Đồ ăn / Điện thoại (25 câu)
        "đặt giúp mình một ly trà sữa trân châu đường đen ít đá",
        "gọi một chiếc xe grab bốn chỗ đến cổng trường đại học nhé",
        "chỉ đường ngắn nhất đi từ quận 1 ra sân bay tân sơn nhất",
        "gọi điện thoại cho mẹ theo danh bạ trên máy giúp tôi",
        "nhắn tin zalo báo bạn cùng nhóm chiều nay họp lúc 2 giờ",
        "kiểm tra hộp thư gmail xem giảng viên hướng dẫn có gửi mail không",
        "hướng dẫn mình cách nấu món bún bò huế chuẩn vị tại nhà",
        "quán phở nào ngon gần đây đang mở cửa buổi tối thế",
        "đặt bàn ăn tối cho bốn người tại nhà hàng lẩu nướng lúc 7 giờ",
        "mua vé xem phim suất chiếu tối thứ bảy tại rạp cgv nhé",
        "kiểm tra đơn hàng shopee của mình giao tới kho nào rồi",
        "nạp thêm năm mươi nghìn tiền điện thoại mạng viettel giùm nha",
        "bị đau đầu sổ mũi thì nên uống thuốc cảm gì cho nhanh khỏi",
        "lịch nghỉ lễ quốc khánh năm nay sinh viên được nghỉ mấy ngày",
        "nhắc tôi mua hai ký cam sành khi đi siêu thị chiều nay",
        "tìm trạm sạc xe máy điện gần vị trí hiện tại nhất đi",
        "gửi định vị gps của tôi cho bạn thân qua messenger nhé",
        "chụp một tấm ảnh selfie bằng camera trước điện thoại nào",
        "mở ứng dụng bản đồ xem đường phạm văn đồng có kẹt xe không",
        "thanh toán hóa đơn tiền nước tháng mười một qua ví điện tử",
        "đặt lịch cắt tóc nam vào chiều chủ nhật tuần này giúp mình",
        "cách ướp thịt nướng mật ong sao cho mềm không bị cháy",
        "một quả trứng gà luộc chứa khoảng bao nhiêu ca lo vậy",
        "tập plank mỗi ngày năm phút có giảm mỡ bụng hiệu quả không",
        "gợi ý quà tặng sinh nhật ý nghĩa cho bạn gái dưới năm trăm nghìn",
        # Nhóm 7: Trò chuyện phiếm / Cảm thán / Nhiễu ASR / Ngoài miền (25 câu)
        "kể cho mình nghe một câu chuyện cười thật hài hước giải trí đi",
        "bạn tên là gì và ai là người đã lập trình ra bạn thế",
        "làm giúp tôi bốn câu thơ lục bát về thời sinh viên nhé",
        "hôm nay mình cảm thấy áp lực vì sắp tới ngày bảo vệ khóa luận",
        "bạn có biết yêu là gì không trả lời thật lòng xem nào",
        "alo alo một hai ba bốn nghe rõ trả lời thử mic chút thôi",
        "ờm à ừ để mình suy nghĩ xem nên làm cái gì tiếp theo đã",
        "xin chào buổi sáng chúc bạn một ngày làm việc thật vui vẻ",
        "cảm ơn bạn nhiều lắm nha bạn thông minh ghê đó",
        "tạm biệt nhé hẹn gặp lại vào buổi chiều tối nay",
        "hôm qua đi học về mắc mưa ướt hết cả cặp sách luôn",
        "chán quá ngồi không chẳng biết kiếm trò gì làm bây giờ",
        "hello can you speak english with me right now please",
        "testing testing microphone check one two three four",
        "úi giời ơi cái bàn phím cơ này gõ kêu lạch cạch đã tai thật",
        "mèo nhà mình hôm nay tự nhiên bỏ ăn nằm lì một góc",
        "cà phê sữa đá sài gòn buổi sáng uống tỉnh cả người",
        "không có gì đâu mình chỉ lỡ tay bấm nhầm nút thu âm thôi",
        "nói linh tinh vài chữ xem hệ thống phản ứng ra sao nhé",
        "chúc mừng năm mới an khang thịnh vượng vạn sự như ý",
        # Nhóm 8: Bẫy ngữ nghĩa gần nhà thông minh nhưng thiết bị/vị trí không thuộc hệ thống (20 câu)
        "bật máy sưởi dầu ở dưới tầng hầm lên cho ấm nhé",
        "mở đèn chùm pha lê trên sân khấu hội trường lớn đi",
        "tắt hệ thống sục jacuzzi trong bồn tắm massage giúp tôi",
        "khóa cửa sổ trời của chiếc xe ô tô đang đậu ngoài đường",
        "bật máy chiếu projector trong phòng thuyết trình số 302",
        "chỉnh ghế massage toàn thân sang chế độ đấm bóp vai gáy",
        "mở cổng rào tự động bằng điều khiển từ xa cho xe tải vào",
        "tắt máy hút mùi công nghiệp ở xưởng sản xuất phía sau",
        "bật đài phun nước nghệ thuật ở giữa hồ cá koi nhé",
        "kiểm tra nồng độ khí đốt bình ga nhà hàng tầng dưới",
        "mở khóa két sắt đựng giấy tờ trong tủ quần áo giúp mình",
        "bật đèn pha xe máy lên chế độ chiếu gần giùm cái",
        "tắt màn hình máy tính để bàn ở góc học tập đi nha",
        "khởi động lại cục phát wifi router mạng viettel trong góc nhà",
        "sạc đầy pin cho chiếc laptop dell trước khi đi học nhé",
        "bật máy in laser in giúp tôi ba bản báo cáo tốt nghiệp",
        "kiểm tra mực nước bể bơi trên tầng thượng còn sạch không",
        "mở thang máy gia đình xuống tầng trệt đón ông bà lên",
        "tắt hệ thống loa phóng thanh thông báo của khu phố đi",
        "bật máy xông tinh dầu sả chanh đuổi muỗi lên giúp nhé",
        "mở máy đọc sách kindle tải cuốn đắc nhân tâm về đọc",
        "kiểm tra dung lượng bộ nhớ icloud trên điện thoại còn trống bao nhiêu",
        "chỉnh bàn nâng hạ chiều cao công thái học lên mức 110 xăng ti mét",
        "bật chế độ chống ồn chủ động trên tai nghe sony giúp mình",
        "tra từ điển tiếng anh từ quantization phát âm như thế nào",
    ]
    assert len(oos) == 180, f"Số câu OOS phải đúng 180, hiện có {len(oos)}"
    return oos


def split_by_template_group(
    records: List[Dict[str, object]],
    seed: int = RANDOM_SEED,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    """Chia 70% train / 15% val / 15% test bằng GroupShuffleSplit theo template_id trên từng intent."""
    train_out: List[Dict[str, object]] = []
    val_out: List[Dict[str, object]] = []
    test_out: List[Dict[str, object]] = []

    by_intent: Dict[str, List[Dict[str, object]]] = {label: [] for label in INTENT_LABELS}
    for rec in records:
        by_intent[str(rec["intent"])].append(rec)

    for intent_idx, intent in enumerate(INTENT_LABELS):
        items = by_intent[intent]
        groups = np.array([str(x["template_id"]) for x in items])
        indices = np.arange(len(items))

        # Bước 1: Tách 70% train và 30% temp theo group template_id
        gss_train = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed + intent_idx)
        train_idx, temp_idx = next(gss_train.split(indices, groups=groups))

        temp_items = [items[i] for i in temp_idx]
        temp_groups = np.array([str(x["template_id"]) for x in temp_items])
        temp_indices = np.arange(len(temp_items))

        # Bước 2: Tách đôi 30% temp thành 15% val và 15% test theo group template_id
        gss_val_test = GroupShuffleSplit(
            n_splits=1, test_size=0.50, random_state=seed + 100 + intent_idx
        )
        val_rel_idx, test_rel_idx = next(gss_val_test.split(temp_indices, groups=temp_groups))

        for i in train_idx:
            row = dict(items[i])
            row["split"] = "train"
            train_out.append(row)
        for i in val_rel_idx:
            row = dict(temp_items[i])
            row["split"] = "val"
            val_out.append(row)
        for i in test_rel_idx:
            row = dict(temp_items[i])
            row["split"] = "test"
            test_out.append(row)

    rng = np.random.default_rng(seed)
    rng.shuffle(train_out)
    rng.shuffle(val_out)
    rng.shuffle(test_out)
    return train_out, val_out, test_out


def write_jsonl(path: Path, rows: Iterable[Dict[str, object]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def build_and_save_splits() -> Dict[str, int]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_records = _expand_templates_for_intent()
    train_rows, val_rows, test_rows = split_by_template_group(all_records)

    n_train = write_jsonl(DATA_DIR / "train.jsonl", train_rows)
    n_val = write_jsonl(DATA_DIR / "val.jsonl", val_rows)
    n_test = write_jsonl(DATA_DIR / "test.jsonl", test_rows)

    print("=" * 70)
    print("ĐÃ SINH DATASET NLU THEO TEMPLATE_ID (GroupShuffleSplit 70 / 15 / 15)")
    print("=" * 70)
    print(f"Tổng số mẫu (train + val + test): {len(all_records)}")
    print(f"  - train.jsonl : {n_train} mẫu ({n_train / len(all_records) * 100:.1f}%)")
    print(f"  - val.jsonl   : {n_val} mẫu ({n_val / len(all_records) * 100:.1f}%)")
    print(f"  - test.jsonl  : {n_test} mẫu ({n_test / len(all_records) * 100:.1f}%)")
    return {"train": n_train, "val": n_val, "test": n_test}


if __name__ == "__main__":
    build_and_save_splits()

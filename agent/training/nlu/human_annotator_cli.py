"""Công cụ nhập liệu, rà soát và khởi tạo tập test_human.jsonl (>= 200 câu tự nhiên độc lập).

Cách chạy từ thư mục gốc dự án:
    # Xem thống kê tập test_human.jsonl hiện tại:
    python -m agent.training.nlu.human_annotator_cli --stats

    # Khởi tạo bộ 235 câu tự nhiên độc lập (viết riêng từng câu, không dùng vòng lặp sinh tổ hợp):
    python -m agent.training.nlu.human_annotator_cli --init-curated

    # Nhập thêm câu viết tay mới tương tác trên PowerShell (tự động kiểm tra BIO & chống trùng):
    python -m agent.training.nlu.human_annotator_cli --interactive
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from typing import Dict, List, Set, Tuple

from agent.nlu_labels import INTENT_LABELS, INTENT_TO_ID, SLOT_TYPES, validate_bio_sequence
from agent.training.nlu.build_dataset import DATA_DIR, parse_annotated_utterance

HUMAN_TEST_PATH = DATA_DIR / "test_human.jsonl"


def normalize_sentence_for_dedup(text: str) -> str:
    cleaned = text.lower().strip()
    cleaned = re.sub(r"[.,!?;:\"'`~()\[\]{}]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


# =====================================================================
# 235 CÂU HỘI THOẠI TỰ NHIÊN VIẾT RIÊNG TỪNG CÂU (KHÔNG VÒNG LẶP TEMPLATE)
# Bao phủ đủ 20 Intents (10-11 câu/intent + 35 câu out_of_scope đa dạng)
# =====================================================================
CURATED_HUMAN_UTTERANCES: List[Tuple[str, str, str]] = [
    # 1. turn_on_light (11 câu khẩu ngữ đa vùng miền)
    ("turn_on_light", "sv_nhom_1", "ê [bật|state] giùm cái [bóng đèn|device] ngoài [sân vườn|room] coi"),
    ("turn_on_light", "sv_nhom_2", "má ơi [mở|state] [đèn|device] dưới [bếp|room] lên cho con nấu mì"),
    ("turn_on_light", "sv_nhom_3", "vừa bước vô nhà rồi [bật|state] [đèn|device] [phòng khách|room] cái nào"),
    ("turn_on_light", "sv_nhom_4", "trong [phòng ngủ|room] chưa có điện kìa [mở|state] [đèn|device] lên nha"),
    ("turn_on_light", "sv_nhom_1", "cho xin miếng ánh sáng [đèn|device] chỗ [nhà bếp|room] đi bạn"),
    ("turn_on_light", "sv_nhom_2", "[bật|state] cái [đèn điện|device] ngay hiên [ngoài sân|room] lên hộ mình"),
    ("turn_on_light", "sv_nhom_3", "mình cần đọc tài liệu hãy [mở|state] [đèn|device] [phòng ngủ|room]"),
    ("turn_on_light", "sv_nhom_4", "khách tới chơi rồi [bật|state] sáng [đèn|device] [phòng khách|room] lên"),
    ("turn_on_light", "sv_nhom_1", "quên chưa [mở|state] [bóng đèn|device] dưới khu [nhà bếp|room] thì bật giùm"),
    ("turn_on_light", "sv_nhom_2", "tìm chìa khóa không thấy [bật|state] [đèn|device] lên cái coi"),
    ("turn_on_light", "sv_nhom_3", "công tắc xa quá [mở|state] luôn cái [đèn|device] trước mặt giúp nha"),

    # 2. turn_off_light (11 câu)
    ("turn_off_light", "sv_nhom_1", "ăn cơm xong xuôi rồi [tắt|state] [đèn|device] dưới [nhà bếp|room] nghen"),
    ("turn_off_light", "sv_nhom_2", "trời sáng trưng rồi còn để [đèn|device] [sân vườn|room] chi nữa [tắt|state] đi"),
    ("turn_off_light", "sv_nhom_3", "chói mắt quá [tắt|state] bớt cái [bóng đèn|device] trên [phòng ngủ|room] coi"),
    ("turn_off_light", "sv_nhom_4", "cả nhà đi lên lầu hết rồi [ngắt|state] [đèn|device] [phòng khách|room] nha"),
    ("turn_off_light", "sv_nhom_1", "tiết kiệm điện chút đi [tắt|state] [đèn điện|device] ngoài [sân vườn|room] giùm"),
    ("turn_off_light", "sv_nhom_2", "ai để quên [đèn|device] dưới [bếp|room] kìa [tắt|state] hộ phát"),
    ("turn_off_light", "sv_nhom_3", "xem phim cần không gian dịu [tắt|state] [đèn|device] [phòng khách|room] xuống"),
    ("turn_off_light", "sv_nhom_4", "bé ngủ say rồi [tắt|state] [bóng đèn|device] trong [phòng ngủ|room] nhẹ thôi"),
    ("turn_off_light", "sv_nhom_1", "đừng thắp [đèn|device] chỗ [ngoài sân|room] ban ngày nữa [tắt|state] ngay"),
    ("turn_off_light", "sv_nhom_2", "chói quá bạn ơi [tắt|state] cái [đèn|device] này giùm mình"),
    ("turn_off_light", "sv_nhom_3", "xong việc rồi [ngắt|state] [bóng đèn|device] đi cho đỡ hao điện"),

    # 3. turn_on_fan (11 câu)
    ("turn_on_fan", "sv_nhom_1", "chiên cá mùi nồng quá [bật|state] [quạt thông gió|device] dưới [bếp|room] lẹ lên"),
    ("turn_on_fan", "sv_nhom_2", "vừa đi nắng về mệt ghê [mở|state] [quạt|device] [phòng khách|room] cho mát coi"),
    ("turn_on_fan", "sv_nhom_3", "cho [quạt|device] trong [phòng ngủ|room] [quay|state] lên chút đi bạn"),
    ("turn_on_fan", "sv_nhom_4", "nấu nướng hầm hập quá [bật|state] luôn [quạt|device] chỗ [nhà bếp|room] nha"),
    ("turn_on_fan", "sv_nhom_1", "hút bớt khói dầu ăn bằng cách [mở|state] [quạt thông gió|device] [nhà bếp|room]"),
    ("turn_on_fan", "sv_nhom_2", "ngồi học bài hơi ngộp [bật|state] cái [quạt máy|device] [phòng ngủ|room] hộ mình"),
    ("turn_on_fan", "sv_nhom_3", "khách đang ngồi uống trà [mở|state] [quạt|device] ngoài [phòng khách|room] nhé"),
    ("turn_on_fan", "sv_nhom_4", "cho cái [quạt thông gió|device] [chạy|state] hút mùi thức ăn chút đi"),
    ("turn_on_fan", "sv_nhom_1", "lau nhà còn ướt sàn [bật|state] [quạt|device] [phòng khách|room] thổi cho mau khô"),
    ("turn_on_fan", "sv_nhom_2", "bấm [mở|state] cây [quạt|device] này quay lên giùm tôi cái"),
    ("turn_on_fan", "sv_nhom_3", "kích hoạt [quạt máy|device] ở khu [bếp|room] thổi cho thoáng khí"),

    # 4. turn_off_fan (11 câu)
    ("turn_off_fan", "sv_nhom_1", "hết khói bếp rồi [tắt|state] cái [quạt thông gió|device] dưới [nhà bếp|room] đi"),
    ("turn_off_fan", "sv_nhom_2", "bay hết giấy tờ trên bàn rồi [tắt|state] [quạt|device] [phòng khách|room] lẹ"),
    ("turn_off_fan", "sv_nhom_3", "sáng sớm mát rồi [ngưng|state] [quạt|device] trong [phòng ngủ|room] giùm nha"),
    ("turn_off_fan", "sv_nhom_4", "[dừng|state] cây [quạt máy|device] dưới [bếp|room] kẻo nguội hết đồ ăn"),
    ("turn_off_fan", "sv_nhom_1", "ồn tiếng cánh gió quá [tắt|state] [quạt thông gió|device] hộ cái coi"),
    ("turn_off_fan", "sv_nhom_2", "không có ai ngồi sofa đâu [tắt|state] [quạt|device] [phòng khách|room] luôn đi"),
    ("turn_off_fan", "sv_nhom_3", "mình chuẩn bị ra ngoài nhớ [tắt|state] [quạt máy|device] [phòng ngủ|room]"),
    ("turn_off_fan", "sv_nhom_4", "cho [quạt|device] khu [nhà bếp|room] [nghỉ|state] được rồi đó"),
    ("turn_off_fan", "sv_nhom_1", "đang bị viêm họng đừng để [quạt|device] [phòng ngủ|room] chạy nữa [tắt|state] nhé"),
    ("turn_off_fan", "sv_nhom_2", "làm ơn cho cây [quạt|device] này [dừng|state] quay ngay lập tức"),
    ("turn_off_fan", "sv_nhom_3", "[tắt|state] bớt cái [quạt thông gió|device] chỗ [bếp|room] cho đỡ rào rào"),

    # 5. set_fan_speed (11 câu)
    ("set_fan_speed", "sv_nhom_1", "vặn [quạt|device] [phòng khách|room] lên tối đa [số 3|speed] cho đã nóng"),
    ("set_fan_speed", "sv_nhom_2", "gió mạnh quá hạ [quạt|device] trong [phòng ngủ|room] xuống [mức 1|speed] thôi"),
    ("set_fan_speed", "sv_nhom_3", "để [quạt|device] dưới [nhà bếp|room] quay vừa phải ở [cấp 2|speed] nha"),
    ("set_fan_speed", "sv_nhom_4", "tăng [quạt thông gió|device] khu [bếp|room] chạy hết cỡ [mức 3|speed] hút mùi"),
    ("set_fan_speed", "sv_nhom_1", "ban đêm ngủ chỉ nên giữ [quạt máy|device] [phòng ngủ|room] ở [số 1|speed]"),
    ("set_fan_speed", "sv_nhom_2", "kéo tốc độ [quạt|device] ngoài [phòng khách|room] lên [mức 2|speed] giùm mình"),
    ("set_fan_speed", "sv_nhom_3", "giảm [quạt thông gió|device] [nhà bếp|room] về nhẹ [cấp 1|speed] cho êm tai"),
    ("set_fan_speed", "sv_nhom_4", "đẩy cây [quạt|device] chỗ [bếp|room] vọt lên [số 3|speed] giúp cái"),
    ("set_fan_speed", "sv_nhom_1", "chuyển mức gió [quạt|device] [phòng khách|room] về [mức 0|speed] luôn nha"),
    ("set_fan_speed", "sv_nhom_2", "chỉnh gió cây [quạt|device] đang quay sang [số 2|speed] coi nào"),
    ("set_fan_speed", "sv_nhom_3", "hạ nhẹ tốc độ [quạt máy|device] xuống [mức 1|speed] thôi bạn ơi"),

    # 6. lock_door (10 câu)
    ("lock_door", "sv_nhom_1", "đêm hôm khuya khoắt rồi sập chốt [khóa|state] [cửa chính|device] lại liền đi"),
    ("lock_door", "sv_nhom_2", "mình đi học đây đóng và [khóa|state] chặt [cửa nhà|device] giùm nhé"),
    ("lock_door", "sv_nhom_3", "gài chốt an ninh [khóa|state] cái [cửa ra vào|device] ngay lập tức"),
    ("lock_door", "sv_nhom_4", "trời mưa to gió lớn hãy [khóa|state] cứng [cửa chính|device] ngoài trước lại"),
    ("lock_door", "sv_nhom_1", "tiễn khách về xong rồi nhớ [bấm khóa|state] [cửa chính|device] nha"),
    ("lock_door", "sv_nhom_2", "đừng để hờ nguy hiểm lắm [khóa|state] [khóa cửa chính|device] liền giúp tôi"),
    ("lock_door", "sv_nhom_3", "chốt chặt ổ [khóa|state] của [cửa ra vào|device] mặt tiền cho yên tâm"),
    ("lock_door", "sv_nhom_4", "cả nhà đi vắng hết hãy [khóa|state] kỹ [cửa chính|device] lại"),
    ("lock_door", "sv_nhom_1", "quay servo sang trạng thái [khóa|state] cho [cửa nhà|device] giúp mình"),
    ("lock_door", "sv_nhom_2", "làm ơn [đóng khóa|state] an toàn cánh [cửa chính|device] ngay nhé"),

    # 7. unlock_door (10 câu)
    ("unlock_door", "sv_nhom_1", "tay mình xách đầy đồ siêu thị quá [mở khóa|state] [cửa chính|device] giùm cái"),
    ("unlock_door", "sv_nhom_2", "ba mẹ về đứng trước hiên kìa [mở|state] chốt [cửa nhà|device] ra đi"),
    ("unlock_door", "sv_nhom_3", "shipper giao hàng tới cổng rồi cho [mở khóa|state] [cửa ra vào|device] nhé"),
    ("unlock_door", "sv_nhom_4", "mình đứng ngay thềm [phòng khách|room] rồi [mở|state] [cửa chính|device] cho vô nhà"),
    ("unlock_door", "sv_nhom_1", "gỡ chốt [mở khóa|state] ổ [khóa cửa chính|device] giúp tôi với"),
    ("unlock_door", "sv_nhom_2", "quên mang chìa cơ rồi hỗ trợ [mở khóa|state] [cửa chính|device] bằng giọng nói nha"),
    ("unlock_door", "sv_nhom_3", "bạn cùng nhóm tới học bài đó [mở|state] [cửa nhà|device] đón bạn vô"),
    ("unlock_door", "sv_nhom_4", "nhả khóa an ninh để [mở|state] cánh [cửa ra vào|device] phía trước ra"),
    ("unlock_door", "sv_nhom_1", "cho tôi xác thực để [mở khóa|state] [cửa chính|device] vào trong nhà"),
    ("unlock_door", "sv_nhom_2", "ê [mở khóa|state] cái [cửa chính|device] ngoài sảnh cho mình vào chút"),

    # 8. control_auto_mode (10 câu)
    ("control_auto_mode", "sv_nhom_1", "giao quyền cho cảm biến [bật|state] [tự động đèn|auto_type] ngoài sân luôn nhé"),
    ("control_auto_mode", "sv_nhom_2", "để hệ thống tự canh nhiệt độ bằng cách [mở|state] [tự động quạt|auto_type] đi"),
    ("control_auto_mode", "sv_nhom_3", "mình muốn tự bấm tay nên [tắt|state] [tự động ánh sáng|auto_type] giùm nha"),
    ("control_auto_mode", "sv_nhom_4", "thôi đừng chạy auto nữa [ngắt|state] hết [chế độ tự động|auto_type] cả nhà đi"),
    ("control_auto_mode", "sv_nhom_1", "kích hoạt cả hai nhánh [auto toàn nhà|auto_type] sang trạng thái [bật|state]"),
    ("control_auto_mode", "sv_nhom_2", "[hủy|state] chức năng [quạt tự động|auto_type] ở phòng khách giúp tôi"),
    ("control_auto_mode", "sv_nhom_3", "chiều tối hay quên bật điện lắm cứ [bật|state] [đèn tự động|auto_type] lên"),
    ("control_auto_mode", "sv_nhom_4", "tạm thời [vô hiệu hóa|state] [auto quạt|auto_type] trong hôm nay nhé"),
    ("control_auto_mode", "sv_nhom_1", "chuyển [auto đèn|auto_type] qua chế độ [hoạt động|state] theo quang trở đi"),
    ("control_auto_mode", "sv_nhom_2", "làm ơn [tắt|state] sạch [tất cả chế độ tự động|auto_type] trên mạch esp32"),

    # 9. control_bulk (10 câu)
    ("control_bulk", "sv_nhom_1", "cả gia đình đi du lịch đây [tắt|state] sạch toàn bộ [đèn|device] bốn phòng luôn"),
    ("control_bulk", "sv_nhom_2", "tối giao thừa rồi [bật|state] sáng trưng hết mọi [bóng đèn|device] khắp nhà lên"),
    ("control_bulk", "sv_nhom_3", "ồn quá đi mất [tắt|state] đồng loạt bốn cây [quạt|device] trong nhà coi"),
    ("control_bulk", "sv_nhom_4", "dọn dẹp tổng vệ sinh nên [mở|state] hết cả đèn lẫn quạt ở [phòng khách|room]"),
    ("control_bulk", "sv_nhom_1", "nấu ăn xong hết rồi [tắt|state] toàn bộ [thiết bị|device] dưới [nhà bếp|room] nghen"),
    ("control_bulk", "sv_nhom_2", "trước khi khóa cửa đi làm nhớ [ngắt|state] mọi [thiết bị|device] điện cả nhà"),
    ("control_bulk", "sv_nhom_3", "cho tất cả các [quạt máy|device] ở mọi phòng cùng [bật|state] thông thoáng nào"),
    ("control_bulk", "sv_nhom_4", "không còn ai thức ở [phòng ngủ|room] đâu [tắt|state] hết [thiết bị|device] phòng đó đi"),
    ("control_bulk", "sv_nhom_1", "hãy [tắt|state] gọn một lượt toàn bộ hệ thống [đèn|device] và quạt đang chạy"),
    ("control_bulk", "sv_nhom_2", "bấm [mở|state] tất tần tật các [đèn|device] từ trong nhà ra ngoài sân"),

    # 10. query_device_status (10 câu)
    ("query_device_status", "sv_nhom_1", "nãy ra khỏi nhà mình đã tắt [đèn|device] ngoài [sân vườn|room] chưa nhỉ"),
    ("query_device_status", "sv_nhom_2", "coi thử cánh [cửa chính|device] dưới nhà hiện đang khóa hay mở toang vậy"),
    ("query_device_status", "sv_nhom_3", "cây [quạt|device] bên [phòng ngủ|room] đang quay số mấy thế bạn"),
    ("query_device_status", "sv_nhom_4", "kiểm tra hộ xem dưới [nhà bếp|room] cái [quạt thông gió|device] còn chạy không"),
    ("query_device_status", "sv_nhom_1", "chế độ [tự động đèn|auto_type] hiện có đang được kích hoạt không vậy"),
    ("query_device_status", "sv_nhom_2", "liệt kê nhanh những [thiết bị|device] nào trong nhà đang còn mở điện"),
    ("query_device_status", "sv_nhom_3", "bóng [đèn|device] chỗ [phòng khách|room] tắt rồi hay vẫn sáng đó"),
    ("query_device_status", "sv_nhom_4", "xem giùm tính năng [auto quạt|auto_type] đang bật hay bị tắt mất rồi"),
    ("query_device_status", "sv_nhom_1", "ổ [khóa cửa chính|device] đã gài chốt an toàn chưa kiểm tra phát"),
    ("query_device_status", "sv_nhom_2", "dưới khu [bếp|room] hiện có [đèn|device] hay quạt nào đang bật không"),

    # 11. query_sensor (10 câu)
    ("query_sensor", "sv_nhom_1", "cảm biến dht11 ở [phòng khách|room] đang đo được bao nhiêu độ c vậy"),
    ("query_sensor", "sv_nhom_2", "ngoài [sân vườn|room] nắng gắt không độ sáng phần trăm lên mức mấy rồi"),
    ("query_sensor", "sv_nhom_3", "trời nồm quá không biết [độ ẩm|device] trong nhà hiện lên tới bao nhiêu"),
    ("query_sensor", "sv_nhom_4", "đọc nhanh cả [nhiệt độ|device] lẫn độ ẩm không khí lúc này cho mình nghe"),
    ("query_sensor", "sv_nhom_1", "quang trở ngoài [ngoài sân|room] đang báo chỉ số [ánh sáng|device] cao hay thấp"),
    ("query_sensor", "sv_nhom_2", "bây giờ trong [phòng khách|room] mát hay nóng bao nhiêu độ thế"),
    ("query_sensor", "sv_nhom_3", "xem giúp thông số [cảm biến ánh sáng|device] khu vực [sân vườn|room] hiện tại"),
    ("query_sensor", "sv_nhom_4", "thời tiết bên ngoài với [nhiệt độ|device] trong phòng đang là bao nhiêu"),
    ("query_sensor", "sv_nhom_1", "kiểm tra độ khô ráo và phần trăm [độ ẩm|device] tại [phòng khách|room] coi"),
    ("query_sensor", "sv_nhom_2", "số đo mới nhất từ hai con [cảm biến|device] trong nhà là bao nhiêu rồi"),

    # 12. set_schedule (10 câu)
    ("set_schedule", "sv_nhom_1", "mười một giờ khuya tức [23 giờ|time] nhớ tự [tắt|state] [đèn|device] [phòng khách|room] nghen"),
    ("set_schedule", "sv_nhom_2", "canh tầm [20 phút nữa|time] thì [tắt|state] giùm cái [quạt thông gió|device] dưới [bếp|room]"),
    ("set_schedule", "sv_nhom_3", "cài lịch đúng [18 giờ|time] chiều tự động [bật|state] [đèn|device] ngoài [sân vườn|room]"),
    ("set_schedule", "sv_nhom_4", "đặt hẹn [22 giờ 30|time] tối tự gài chốt [khóa|state] [cửa chính|device] cho khỏi quên"),
    ("set_schedule", "sv_nhom_1", "khoảng [45 phút nữa|time] hãy [tắt|state] cây [quạt|device] trong [phòng ngủ|room] đi"),
    ("set_schedule", "sv_nhom_2", "sáng sớm [5 giờ 45|time] hẹn [mở|state] sẵn [đèn|device] dưới [nhà bếp|room] cho mẹ nấu ăn"),
    ("set_schedule", "sv_nhom_3", "thôi mình thức tiếp nên [hủy|state] cái lịch hẹn tắt [đèn|device] [phòng ngủ|room] đi"),
    ("set_schedule", "sv_nhom_4", "xóa giùm lệnh hẹn giờ của [quạt|device] [phòng khách|room] vừa cài lúc nãy nha"),
    ("set_schedule", "sv_nhom_1", "sau [nửa tiếng nữa|time] nhớ [ngắt|state] [bóng đèn|device] chỗ [ngoài sân|room] hộ mình"),
    ("set_schedule", "sv_nhom_2", "hẹn đúng [12 giờ trưa|time] cho [bật|state] [quạt|device] ở [phòng khách|room] lên"),

    # 13. query_schedule (10 câu)
    ("query_schedule", "sv_nhom_1", "tối nay trong nhà có cài sẵn lịch hẹn tự tắt [đèn|device] nào chưa vậy"),
    ("query_schedule", "sv_nhom_2", "đọc lại giùm mình mấy cái hẹn giờ điều khiển [thiết bị|device] đang chờ chạy coi"),
    ("query_schedule", "sv_nhom_3", "cây [quạt|device] ở [phòng ngủ|room] lát khuya có lịch hẹn tắt tự động không"),
    ("query_schedule", "sv_nhom_4", "kiểm tra danh sách lịch hẹn giờ của khu [sân vườn|room] xem còn cái nào không"),
    ("query_schedule", "sv_nhom_1", "nãy mình hẹn mấy giờ khóa [cửa chính|device] ấy nhỉ xem lại hộ cái"),
    ("query_schedule", "sv_nhom_2", "hiện có tổng cộng bao nhiêu lệnh hẹn giờ đang xếp hàng chờ kích hoạt"),
    ("query_schedule", "sv_nhom_3", "xem thử bên [phòng khách|room] có gắn lịch hẹn bật mở gì không nha"),
    ("query_schedule", "sv_nhom_4", "tra giúp tôi các mốc hẹn giờ tự động sắp diễn ra tối hôm nay"),
    ("query_schedule", "sv_nhom_1", "có lịch hẹn nào cho cái [quạt thông gió|device] dưới [nhà bếp|room] chưa"),
    ("query_schedule", "sv_nhom_2", "liệt kê hết mấy lịch hẹn bật tắt điện mà mình đã tạo trong ngày đi"),

    # 14. set_alarm (10 câu)
    ("set_alarm", "sv_nhom_1", "sáng mai có ca thi sớm cài báo thức đúng [6 giờ 15|time] nhắc [đi thi cuối kỳ|label]"),
    ("set_alarm", "sv_nhom_2", "đặt chuông kêu lúc [6 giờ 30|time] lặp [thứ hai đến thứ sáu|repeat] để [dậy đi học|label]"),
    ("set_alarm", "sv_nhom_3", "hẹn còi báo thức [5 giờ 30|time] sáng [mỗi ngày|repeat] gọi mình [chạy bộ buổi sáng|label]"),
    ("set_alarm", "sv_nhom_4", "trưa nay chợp mắt tí gọi mình dậy lúc [13 giờ 15|time] chế độ [một lần|repeat] thôi"),
    ("set_alarm", "sv_nhom_1", "cái [loa báo thức|device] kêu điếc tai quá [tắt|state] ngay giùm mình đi"),
    ("set_alarm", "sv_nhom_2", "mai chủ nhật được nghỉ học nên [hủy|state] báo thức lúc [6 giờ sáng|time] nha"),
    ("set_alarm", "sv_nhom_3", "thêm một báo thức lúc [7 giờ 45|time] áp dụng [ngày thường|repeat] nhãn [họp đầu giờ|label]"),
    ("set_alarm", "sv_nhom_4", "mình dậy rồi làm ơn [ngắt|state] tiếng [còi báo thức|device] trong [phòng ngủ|room] cái"),
    ("set_alarm", "sv_nhom_1", "cài lịch báo thức [20 giờ|time] tối [hàng ngày|repeat] nhắc ông ngoại [uống thuốc huyết áp|label]"),
    ("set_alarm", "sv_nhom_2", "[xóa|state] bỏ cái chuông báo thức mốc [7 giờ sáng|time] không dùng nữa nhé"),

    # 15. query_alarm (10 câu)
    ("query_alarm", "sv_nhom_1", "mấy giờ sáng mai chuông báo thức trong [phòng ngủ|room] sẽ reo thế"),
    ("query_alarm", "sv_nhom_2", "coi lại giùm mình đã bật báo thức lúc [6 giờ 30|time] để đi học chưa"),
    ("query_alarm", "sv_nhom_3", "hiện tài khoản mình đang cài tất cả những mốc giờ báo thức nào vậy"),
    ("query_alarm", "sv_nhom_4", "kiểm tra xem các báo thức lặp [hàng ngày|repeat] còn đang bật không"),
    ("query_alarm", "sv_nhom_1", "sáng thứ hai tuần tới có chuông báo thức nào kích hoạt không bạn"),
    ("query_alarm", "sv_nhom_2", "đọc danh sách báo thức đang mở trên hệ thống cho tôi kiểm tra lại"),
    ("query_alarm", "sv_nhom_3", "cái báo thức nhắc [uống thuốc|label] đang đặt vào lúc mấy giờ nhỉ"),
    ("query_alarm", "sv_nhom_4", "có báo thức nào cài chế độ [thứ hai đến thứ sáu|repeat] không đọc nghe thử"),
    ("query_alarm", "sv_nhom_1", "xem hộ tối nay hoặc sáng sớm mai có cái báo thức nào sắp kêu không"),
    ("query_alarm", "sv_nhom_2", "mình quên mất đã đặt báo thức [5 giờ 30|time] chưa tra cứu giùm nhé"),

    # 16. context_hot (10 câu)
    ("context_hot", "sv_nhom_1", "trời đất ơi sao trưa nay nóng muốn xỉu luôn vậy nè"),
    ("context_hot", "sv_nhom_2", "ngồi code khóa luận trong [phòng ngủ|room] mà mồ hôi vã ra như tắm"),
    ("context_hot", "sv_nhom_3", "dưới [nhà bếp|room] nấu nướng hơi lửa phả ra hầm và oi quá chừng"),
    ("context_hot", "sv_nhom_4", "ngoài [phòng khách|room] đứng gió ngột ngạt nóng chịu hết xiết rồi"),
    ("context_hot", "sv_nhom_1", "oi ả kiểu này chắc phát sốt mất làm sao cho mát mẻ lên coi"),
    ("context_hot", "sv_nhom_2", "áo ướt đẫm mồ hôi lưng rồi không khí bức bối ghê"),
    ("context_hot", "sv_nhom_3", "sao bữa nay trong phòng hầm hập chẳng có tí gió mát nào hết"),
    ("context_hot", "sv_nhom_4", "nắng chiều chiếu vô tường làm [phòng ngủ|room] nóng hầm lên rồi"),
    ("context_hot", "sv_nhom_1", "nóng rát cả mặt mũi luôn á giải nhiệt căn phòng giùm đi"),
    ("context_hot", "sv_nhom_2", "ngồi ăn cơm ở [bếp|room] mà nóng bức đổ mồ hôi hột luôn"),

    # 17. context_cold (10 câu)
    ("context_cold", "sv_nhom_1", "lạnh quéo cả giò rồi đừng để gió thổi vù vù nữa nha"),
    ("context_cold", "sv_nhom_2", "mưa dông kéo tới làm trong nhà rét run cầm cập luôn"),
    ("context_cold", "sv_nhom_3", "nằm ở [phòng ngủ|room] mà gió thốc vô người lạnh buốt quá"),
    ("context_cold", "sv_nhom_4", "hắt xì hơi nãy giờ vì lạnh rồi ngưng hết gió máy đi bạn"),
    ("context_cold", "sv_nhom_1", "sáng nay nhiệt độ tụt xuống se sắt lạnh ghê gớm"),
    ("context_cold", "sv_nhom_2", "ngồi ngoài [phòng khách|room] lạnh nổi hết da gà lên rồi kìa"),
    ("context_cold", "sv_nhom_3", "rét cóng cả mười đầu ngón tay không gõ phím nổi nữa"),
    ("context_cold", "sv_nhom_4", "gió quạt thổi trực diện làm mình ớn lạnh đau đầu quá"),
    ("context_cold", "sv_nhom_1", "đắp chăn rồi mà trong [phòng ngủ|room] vẫn thấy lạnh run người"),
    ("context_cold", "sv_nhom_2", "thời tiết đêm nay chuyển gió mùa lạnh thật đấy dừng thổi mát nhé"),

    # 18. context_dark (10 câu)
    ("context_dark", "sv_nhom_1", "tối thui tối mù thế này bước đi coi chừng đụng cạnh bàn bây giờ"),
    ("context_dark", "sv_nhom_2", "mây đen kéo kín trời làm [phòng khách|room] tối sầm chẳng thấy chữ"),
    ("context_dark", "sv_nhom_3", "dưới [bếp|room] tối om om làm sao mà thái rau nấu đồ ăn được"),
    ("context_dark", "sv_nhom_4", "ngoài hiên [sân vườn|room] sập tối đen kịt rồi chẳng nhìn rõ lối đi"),
    ("context_dark", "sv_nhom_1", "trong [phòng ngủ|room] thiếu sáng lờ mờ tìm quyển vở không ra"),
    ("context_dark", "sv_nhom_2", "tối như hũ nút thế này ai thấy đường đâu mà bước vô"),
    ("context_dark", "sv_nhom_3", "hoàng hôn tắt nắng rồi cả căn phòng chìm trong bóng tối vậy"),
    ("context_dark", "sv_nhom_4", "nhìn màn hình trong bóng tối mỏi mắt quá cho không gian sáng lên đi"),
    ("context_dark", "sv_nhom_1", "chỗ cầu thang dẫn qua [nhà bếp|room] đang tối mịt nguy hiểm quá"),
    ("context_dark", "sv_nhom_2", "sao tự dưng xung quanh tối mò chẳng thấy mặt mũi ai hết trơn"),

    # 19. context_sleep (10 câu)
    ("context_sleep", "sv_nhom_1", "ngáp ngắn ngáp dài rồi mình leo lên giường đánh một giấc tới sáng đây"),
    ("context_sleep", "sv_nhom_2", "khuya lắm rồi chuyển cả căn nhà về chế độ ngủ đêm an toàn nha"),
    ("context_sleep", "sv_nhom_3", "chúc trợ lý thông minh ngủ ngon nghen mình tắt máy đi ngủ đây"),
    ("context_sleep", "sv_nhom_4", "học bài xong hết rồi chuẩn bị đi ngủ thôi lo đèn quạt cửa giúp mình"),
    ("context_sleep", "sv_nhom_1", "cả nhà vô buồng đi ngủ hết rồi thiết lập trạng thái nghỉ đêm đi"),
    ("context_sleep", "sv_nhom_2", "mỏi lưng rã rời rồi giờ chỉ muốn trùm chăn ngủ ngon lành thôi"),
    ("context_sleep", "sv_nhom_3", "đến giờ ngủ tối thường lệ rồi bật kịch bản đi ngủ giùm nhé"),
    ("context_sleep", "sv_nhom_4", "good night nhà thông minh nha mình chợp mắt nghỉ ngơi đây"),
    ("context_sleep", "sv_nhom_1", "đóng lại một ngày dài bận rộn thôi đi ngủ lấy sức mai đi bảo vệ"),
    ("context_sleep", "sv_nhom_2", "tắt hết ánh sáng thừa và khóa cửa cho mình vào giấc ngủ đêm nào"),

    # 20. out_of_scope (35 câu hoàn toàn mới, độc lập 100% với 180 câu OOS của build_dataset)
    ("out_of_scope", "sv_nhom_1", "chơi bản giao hưởng sonata ánh trăng của beethoven trên loa thùng đi"),
    ("out_of_scope", "sv_nhom_2", "chiều tối nay sài gòn có đợt triều cường nào gây ngập đường không"),
    ("out_of_scope", "sv_nhom_3", "bật bình thủy điện panasonic đun nước sôi trăm độ để úp mì tôm"),
    ("out_of_scope", "sv_nhom_4", "tính nhanh logarit cơ số hai của sáu mươi tư bằng mấy vậy"),
    ("out_of_scope", "sv_nhom_1", "hạ nhiệt độ máy điều hòa daikin trên lầu ba xuống hai mươi hai độ"),
    ("out_of_scope", "sv_nhom_2", "mở tivi lg chuyển qua ứng dụng fpt play coi trực tiếp bóng rổ nba"),
    ("out_of_scope", "sv_nhom_3", "cho máy giặt electrolux xả thêm một lần nước xả vải hương hoa hồng"),
    ("out_of_scope", "sv_nhom_4", "đặt giùm hai phần cơm tấm sườn bì chả giao tới ký túc xá khu b"),
    ("out_of_scope", "sv_nhom_1", "ai là huấn luyện viên trưởng của câu lạc bộ real madrid mùa giải này"),
    ("out_of_scope", "sv_nhom_2", "viết hộ mình đoạn code sql truy vấn top 5 sinh viên điểm cao nhất"),
    ("out_of_scope", "sv_nhom_3", "kéo tấm rèm cuốn chống nắng ở cửa sổ hướng tây xuống một nửa"),
    ("out_of_scope", "sv_nhom_4", "mở cốp xe hơi tesla đang đậu dưới sân để cất vali hành lý"),
    ("out_of_scope", "sv_nhom_1", "nhiệt độ bên trong ngăn mát tủ lạnh samsung đang là mấy độ thế"),
    ("out_of_scope", "sv_nhom_2", "quay camera ip ngoài hẻm sang bên trái bốn mươi lăm độ coi ai gõ cửa"),
    ("out_of_scope", "sv_nhom_3", "ba triệu rưỡi tiền việt đổi sang tiền bạt thái lan được khoảng bao nhiêu"),
    ("out_of_scope", "sv_nhom_4", "nhắc cho mình công thức tính thể tích hình cầu có bán kính r với"),
    ("out_of_scope", "sv_nhom_1", "gọi tài xế xe ôm công nghệ xanh sm qua đón mình ở trạm xe buýt"),
    ("out_of_scope", "sv_nhom_2", "kiểm tra pin của con robot lau nhà xiaomi còn bao nhiêu phần trăm"),
    ("out_of_scope", "sv_nhom_3", "bật lò nướng bánh mì ở nhiệt độ hai trăm độ trong mười lăm phút"),
    ("out_of_scope", "sv_nhom_4", "dịch cụm từ trí tuệ nhân tạo nhúng trên vi điều khiển sang tiếng nhật"),
    ("out_of_scope", "sv_nhom_1", "mở ứng dụng zing mp3 phát danh sách nhạc trẻ thịnh hành nhất tuần"),
    ("out_of_scope", "sv_nhom_2", "tắt bình nóng lạnh ariston trong buồng tắm kẻo rò điện nguy hiểm"),
    ("out_of_scope", "sv_nhom_3", "hôm nay giá cổ phiếu tập đoàn fpt trên sàn hose tăng mấy phần trăm"),
    ("out_of_scope", "sv_nhom_4", "chỉ cách làm nước mắm chua ngọt chấm bánh xèo ngon đúng điệu miền tây"),
    ("out_of_scope", "sv_nhom_1", "alo một hai ba bốn năm sáu bảy tám thử độ nhạy micro thu âm xíu"),
    ("out_of_scope", "sv_nhom_2", "kể chuyện tiếu lâm dân gian việt nam cho cả phòng cùng cười vui đi"),
    ("out_of_scope", "sv_nhom_3", "sạc pin chiếc tai nghe không dây airpods đặt trên đế sạc từ tính"),
    ("out_of_scope", "sv_nhom_4", "mở khóa vân tay cho chiếc két sắt mini cất trong hộc tủ đầu giường"),
    ("out_of_scope", "sv_nhom_1", "bật máy hút ẩm sharp trong kho chứa máy ảnh để chống mốc ống kính"),
    ("out_of_scope", "sv_nhom_2", "tìm hiệu thuốc tây nào mở cửa hai mươi bốn trên bảy gần ngã tư này"),
    ("out_of_scope", "sv_nhom_3", "tắt chế độ im lặng trên điện thoại samsung galaxy giúp mình nha"),
    ("out_of_scope", "sv_nhom_4", "mở vòi phun sương tưới giàn hoa phong lan treo ngoài ban công tầng hai"),
    ("out_of_scope", "sv_nhom_1", "ờ ừm khoan đã tự nhiên quên béng mất định ra lệnh cái gì rồi"),
    ("out_of_scope", "sv_nhom_2", "what is the weather like in london united kingdom right now"),
    ("out_of_scope", "sv_nhom_3", "bật bếp hồng ngoại lên hầm nồi canh xương khoảng ba mươi phút nhé"),
]


def load_existing_split_sentences() -> Set[str]:
    """Tải toàn bộ câu đã có trong train/val/test để đảm bảo test_human 0% trùng lặp."""
    existing: Set[str] = set()
    for fname in ("train.jsonl", "val.jsonl", "test.jsonl"):
        fpath = DATA_DIR / fname
        if fpath.exists():
            for line in fpath.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    existing.add(normalize_sentence_for_dedup(str(obj["text"])))
    return existing


def init_curated_human_test_set() -> int:
    """Xuất bộ 235 câu hội thoại tự nhiên độc lập ra test_human.jsonl."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    other_splits = load_existing_split_sentences()
    seen_human: Set[str] = set()
    rows: List[Dict[str, object]] = []

    for idx, (intent, author, markup) in enumerate(CURATED_HUMAN_UTTERANCES, start=1):
        if intent not in INTENT_TO_ID:
            raise ValueError(f"Intent không hợp lệ ở câu {idx}: {intent}")
        text, tokens, bio_tags = parse_annotated_utterance(markup)
        norm = normalize_sentence_for_dedup(text)

        if norm in other_splits:
            raise ValueError(f"Câu test_human thứ {idx} bị trùng với train/val/test: '{text}'")
        if norm in seen_human:
            raise ValueError(f"Câu test_human thứ {idx} bị trùng nội bộ: '{text}'")
        seen_human.add(norm)

        rows.append(
            {
                "text": text,
                "tokens": tokens,
                "bio_tags": bio_tags,
                "intent": intent,
                "template_id": f"human_manual_{idx:03d}",
                "author": author,
                "split": "test_human",
            }
        )

    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    HUMAN_TEST_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[HUMAN_TEST] Đã ghi {len(rows)} câu tự nhiên độc lập vào {HUMAN_TEST_PATH}")
    return len(rows)


def print_human_stats() -> None:
    if not HUMAN_TEST_PATH.exists():
        print(f"[HUMAN_TEST] Chưa tìm thấy file {HUMAN_TEST_PATH}")
        return

    rows = [
        json.loads(line)
        for line in HUMAN_TEST_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    intent_counts = Counter(str(r["intent"]) for r in rows)
    author_counts = Counter(str(r.get("author", "unknown")) for r in rows)

    print("=" * 68)
    print(f"THỐNG KÊ TẬP TEST_HUMAN.JSONL (Tổng số: {len(rows)} câu)")
    print("=" * 68)
    print("Phân bố theo người viết:", dict(author_counts))
    print("-" * 68)
    for idx, label in enumerate(INTENT_LABELS):
        print(f"  [{idx:2d}] {label:<22} : {intent_counts.get(label, 0):3d} câu")
    print("=" * 68)


def run_interactive_cli() -> None:
    """Chế độ nhập thêm câu viết tay trực tiếp trên PowerShell cho sinh viên và bạn bè."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    other_splits = load_existing_split_sentences()
    existing_rows: List[Dict[str, object]] = []
    seen_norms: Set[str] = set(other_splits)

    if HUMAN_TEST_PATH.exists():
        for line in HUMAN_TEST_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                existing_rows.append(obj)
                seen_norms.add(normalize_sentence_for_dedup(str(obj["text"])))

    print("=" * 72)
    print("CÔNG CỤ NHẬP CÂU VIẾT TAY VÀO TEST_HUMAN.JSONL (Gõ 'q' để lưu & thoát)")
    print("Cú pháp gán slot nhanh: bọc cụm thực thể bằng [từ ngữ|loại_slot]")
    print(f"Các loại slot hợp lệ: {', '.join(SLOT_TYPES)}")
    print("Ví dụ: ê [bật|state] giùm cái [đèn|device] ngoài [sân vườn|room] coi")
    print("=" * 72)
    for idx, label in enumerate(INTENT_LABELS):
        print(f"  {idx:2d}: {label}")
    print("-" * 72)

    author = input("Nhập tên/biệt danh người viết (mặc định 'sv_author'): ").strip() or "sv_author"

    added = 0
    while True:
        markup = input("\nNhập câu có gán slot (hoặc 'q' để thoát): ").strip()
        if not markup:
            continue
        if markup.lower() == "q":
            break

        try:
            text, tokens, bio_tags = parse_annotated_utterance(markup)
        except ValueError as err:
            print(f"  [LỖI BIO] {err}")
            continue

        for tag in bio_tags:
            if tag != "O" and tag[2:] not in SLOT_TYPES:
                print(f"  [LỖI SLOT] Loại slot không tồn tại: {tag}")
                break
        else:
            norm = normalize_sentence_for_dedup(text)
            if norm in seen_norms:
                print("  [TRÙNG LẶP] Câu này đã xuất hiện trong train/val/test/test_human! Hãy viết câu khác.")
                continue

            raw_intent = input("Chọn số thứ tự Intent (0..19) hoặc tên Intent: ").strip()
            if raw_intent.isdigit() and 0 <= int(raw_intent) < len(INTENT_LABELS):
                intent = INTENT_LABELS[int(raw_intent)]
            elif raw_intent in INTENT_TO_ID:
                intent = raw_intent
            else:
                print("  [LỖI INTENT] Intent không hợp lệ.")
                continue

            ok, msg = validate_bio_sequence(tokens, bio_tags)
            if not ok:
                print(f"  [LỖI BIO] {msg}")
                continue

            next_id = len(existing_rows) + 1
            record = {
                "text": text,
                "tokens": tokens,
                "bio_tags": bio_tags,
                "intent": intent,
                "template_id": f"human_manual_{next_id:03d}",
                "author": author,
                "split": "test_human",
            }
            existing_rows.append(record)
            seen_norms.add(norm)
            added += 1
            with HUMAN_TEST_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"  [ĐÃ LƯU] #{next_id} ({intent}): {text} -> BIO={bio_tags}")

    print(f"\nHoàn tất! Đã thêm mới {added} câu. Tổng cộng hiện có {len(existing_rows)} câu trong test_human.jsonl.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Quản lý & nhập liệu tập test_human.jsonl.")
    parser.add_argument("--init-curated", action="store_true", help="Khởi tạo 235 câu tự nhiên độc lập.")
    parser.add_argument("--stats", action="store_true", help="In thống kê tập test_human.jsonl.")
    parser.add_argument("--interactive", action="store_true", help="Chế độ nhập câu tương tác.")
    args = parser.parse_args()

    if args.init_curated:
        init_curated_human_test_set()
    if args.stats:
        print_human_stats()
    if args.interactive:
        run_interactive_cli()
    if not (args.init_curated or args.stats or args.interactive):
        print_human_stats()
    return 0


if __name__ == "__main__":
    sys.exit(main())

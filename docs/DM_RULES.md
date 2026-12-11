# Luật Quản Lý Hội Thoại Đa Lượt & Ngữ Cảnh (Dialog Manager Rules)

Tài liệu này quy định chi tiết hành vi của `DialogManager` (`agent/dialog_manager.py`). Mọi tương tác phần cứng từ `DialogManager` bắt buộc đi qua `HomeActionPort` (`agent/ports.py`), tuyệt đối không import `backend/`.

---

## 1. Bảng Luật Xử Lý Ngữ Cảnh Tự Nhiên (`context_*`)

Khi người dùng nói câu thể hiện trạng thái môi trường hoặc sinh hoạt thay vì chỉ định trực tiếp từng thiết bị, NLU phân loại vào các intent ngữ cảnh và `DialogManager` thực thi đúng bảng luật sau:

| Intent Ngữ Cảnh | Ví dụ câu nói người dùng | Luật thực thi chính xác |
| :--- | :--- | :--- |
| `context_hot` | *"Trời nóng quá"*, *"Ở đây oi bức ghê"* | Bật quạt ở **phòng đang hội thoại** lên **`speed = 2`**. Nếu trong phiên hội thoại chưa có phòng ngữ cảnh, mặc định chọn **Phòng Khách (`id=5` — Quạt Phòng Khách)** ở **`speed = 2`**. (Lưu ý: nếu phòng đang hội thoại là Sân Vườn không có quạt, thông báo rõ Sân Vườn không có quạt hoặc gợi ý quạt Phòng Khách). |
| `context_cold` | *"Lạnh quá"*, *"Rét rồi tắt bớt gió đi"* | **Tắt toàn bộ quạt đang chạy** trong nhà về **`speed = 0`** (kiểm tra các quạt `id` từ `5..8` đang có `speed > 0`, hoặc gửi lệnh đặt `speed = 0`). |
| `context_dark` | *"Tối quá không thấy đường"*, *"Hơi tối rồi"* | Bật đèn ở **phòng đang hội thoại** sang **`"ON"`**. Nếu chưa có phòng ngữ cảnh trong phiên hội thoại, mặc định bật **Đèn Phòng Khách (`id=1`)**. |
| `context_sleep` | *"Đi ngủ thôi"*, *"Chúc ngủ ngon nhé"*, *"Bật chế độ đi ngủ"* | Thực thi combo 3 tác vụ an toàn:<br>1. **Tắt toàn bộ 4 đèn (`id = 1, 2, 3, 4`)** → `"OFF"`.<br>2. **Đặt Quạt Phòng Ngủ (`id = 6`) ở mức `speed = 1`**.<br>3. **Khóa Cửa Chính (`id = 11`)** → `"LOCK"`. |

---

## 2. Quản Lý Trạng Thái Phiên Hội Thoại Theo `user_id` & TTL

Mỗi `user_id` có một bộ nhớ ngữ cảnh độc lập (`UserDialogState`), tránh trộn lẫn hội thoại giữa nhiều tài khoản sử dụng cùng lúc.

### 2.1. Thời Gian Sống (TTL) Của Các Trạng Thái Chờ

| Trạng thái chờ | Mục đích | Giới hạn Số lượt (Turns) | Giới hạn Thời gian (Giây) | Hành vi khi hết TTL |
| :--- | :--- | :---: | :---: | :--- |
| `waiting_room` | Người dùng ra lệnh thiếu tên phòng (ví dụ: *"Bật đèn lên"*, *"Chỉnh quạt số 3"*) → Bot hỏi lại: *"Bạn muốn bật đèn ở phòng nào?"* | Tối đa **2 lượt** | Hoặc **120 giây** | Tự động xóa `waiting_room`, xử lý câu mới như một lượt độc lập từ đầu. |
| `pending_action` | Chờ xác nhận hành động nhạy cảm (ví dụ: xác nhận kèm mã PIN để mở khóa Cửa Chính `id=11`, hoặc xác nhận thao tác hàng loạt cần hỏi lại) | Tối đa **2 lượt** | Hoặc **90 giây** | Tự động hủy `pending_action`, không thực thi lệnh cũ và thông báo phiên xác nhận đã hết hạn nếu người dùng mới gửi PIN muộn. |

### 2.2. Nhớ Phòng Đang Hội Thoại (`current_room`)
- Khi người dùng thực hiện thành công một lệnh có gắn phòng cụ thể (ví dụ: *"Bật đèn phòng ngủ"* → `room_id = 2`), `DialogManager` cập nhật `current_room = 2` cho `user_id` đó (kèm timestamp) để phục vụ các câu nối tiếp theo ngữ cảnh như *"Nóng quá"* (`context_hot` → bật Quạt Phòng Ngủ `id=6` lên `speed=2`).
- Nếu lệnh thiếu phòng đối với câu điều khiển trực tiếp (`turn_on_light`, `turn_off_light`, `turn_on_fan`, `set_fan_speed`...) và thiết bị đó có mặt ở nhiều phòng, ưu tiên chuyển sang trạng thái `waiting_room` và đặt `requires_confirmation = True` để hỏi rõ phòng, tránh bật nhầm thiết bị phòng khác.

---

## 3. Luật An Ninh Khóa Cửa Bằng Giọng Nói (`VOICE_DOOR_PIN`)

Cửa Chính (`id=11`, `type="door_lock"`) là thiết bị an ninh trọng yếu nên áp dụng quy tắc bất đối xứng giữa **Khóa cửa** và **Mở khóa cửa**:

1. **Khóa cửa (`LOCK` Cửa Chính `id=11`)**:
   - Là thao tác tăng cường an toàn → thực thi **ngay lập tức**, không cần hỏi mã PIN.
2. **Mở khóa cửa (`UNLOCK` Cửa Chính `id=11`) qua Giọng nói hoặc Chat**:
   - **BẮT BUỘC** luôn phải đi qua bước xác nhận kèm mã PIN 4 chữ số (`VOICE_DOOR_PIN` cấu hình trong `.env`), ngay cả khi người dùng đọc sẵn PIN ở câu đầu hay chưa.
   - **Lượt 1 (Yêu cầu mở cửa)**:
     - Ví dụ người dùng nói: *"Mở cửa chính ra"* hoặc *"Mở khóa cửa chính"*.
     - `DialogManager` **tuyệt đối chưa gửi lệnh `UNLOCK`**, lưu `pending_action = {"type": "unlock_door", "device_id": 11, ...}` với TTL **2 lượt / 90 giây**, trả về `requires_confirmation = True` và câu hỏi chuẩn:
       > *"Để mở khóa cửa chính, vui lòng xác nhận kèm mã PIN."*
   - **Lượt 2 (Cung cấp xác nhận + mã PIN)**:
     - Trích xuất dãy 4 chữ số trong `transcript` (hỗ trợ cả chữ số `"1234"` lẫn cách đọc từng chữ số tiếng Việt đã qua `stt_normalizer` như `"một hai ba bốn"` → `"1234"`).
     - Nếu người dùng từ chối (*"Hủy"*, *"Thôi không mở nữa"*) → xóa `pending_action`, trả `requires_confirmation = False`, báo đã hủy lệnh mở cửa.
     - Nếu mã PIN **khớp 100%** với `VOICE_DOOR_PIN`: xóa `pending_action`, gọi `home_port.control_device(device_id=11, action="UNLOCK")`, trả `requires_confirmation = False` và phản hồi đã mở khóa Cửa Chính.
     - Nếu mã PIN **sai hoặc chưa có PIN**: giảm số lượt còn lại của `pending_action`; nếu vẫn còn lượt trong TTL thì báo sai mã PIN và cho nhập lại (`requires_confirmation = True`), nếu hết 2 lượt hoặc quá 90 giây thì hủy `pending_action` ngay (`requires_confirmation = False`) và từ chối mở cửa.
   - **Bảo mật log**: Tuyệt đối không ghi giá trị thật của `VOICE_DOOR_PIN` vào log hệ thống; trong bảng `conversations` nếu câu trả lời của người dùng chứa đúng chuỗi `VOICE_DOOR_PIN`, che thành `"****"` trước khi lưu xuống DB.

---

## 4. Xử Lý Ngoài Phạm Vi (`out_of_scope`) & Lỗi Phần Cứng

1. **`out_of_scope` hoặc Độ tự tin NLU thấp hơn `NLU_THRESHOLD`**:
   - Khi NLU dự đoán `intent == "out_of_scope"` hoặc `confidence < NLU_THRESHOLD` (và người dùng hiện không ở trong trạng thái trả lời `waiting_room` / `pending_action` hợp lệ):
   - Không gọi bất kỳ lệnh điều khiển nào tới `HomeActionPort`.
   - Phản hồi lịch sự rằng hệ thống chỉ hỗ trợ điều khiển và tra cứu các thiết bị trong Nhà Thông Minh (Đèn, Quạt, Cảm biến nhiệt ẩm/ánh sáng, Cửa chính, Báo thức, Hẹn giờ tại 4 phòng).
2. **Phản hồi trung thực theo ACK phần cứng**:
   - Chỉ khi `HomeActionPort` trả kết quả thành công (đã nhận ACK từ ESP32) thì `dm_output` mới mang trạng thái `"success"` để NLG phát câu *"Đã bật..."*.
   - Nếu `HomeActionPort` báo `ESP32_OFFLINE` hoặc `ESP32_ACK_TIMEOUT`, `dm_output` bắt buộc chuyển sang trạng thái lỗi tương ứng để NLG thông báo trung thực cho người dùng (*"Hiện không thể kết nối với bộ điều khiển ESP32..."* hoặc *"Thiết bị chưa phản hồi kịp..."*), tuyệt đối không báo thành công giả.

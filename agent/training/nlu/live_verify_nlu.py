"""Công cụ kiểm chứng trung thực 100% cho mô hình MicroBERT ONNX Int8 (không hardcode, không if-else).

Cách chạy từ thư mục gốc dự án:
    # Chạy kiểm chứng đồ thị ONNX + chấm điểm lại trực tiếp 701 câu test + mở chế độ gõ câu tự do:
    python -m agent.training.nlu.live_verify_nlu

    # Chỉ chạy kiểm chứng tự động (không mở vòng lặp nhập phím):
    python -m agent.training.nlu.live_verify_nlu --no-interactive
"""

from __future__ import annotations

import argparse
from collections import Counter
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List

import numpy as np
import onnx
from seqeval.metrics import f1_score as seqeval_f1_score
from sklearn.metrics import accuracy_score, f1_score

from agent.nlu_labels import ID_TO_INTENT, INTENT_TO_ID
from agent.nlu_onnx import DEFAULT_ONNX_INT8, MicroBertOnnxNLU
from agent.training.nlu.micro_bert_model import encode_words_with_spm

DATA_DIR = Path(__file__).resolve().parent / "data"
OOS_ID = INTENT_TO_ID["out_of_scope"]


def inspect_onnx_graph(onnx_path: Path) -> None:
    """Đọc trực tiếp cấu trúc đồ thị tính toán bên trong file nhị phân .onnx."""
    sha256 = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    model = onnx.load(str(onnx_path))
    op_counts = Counter(node.op_type for node in model.graph.node)

    print("=" * 76)
    print("1. KIỂM TRA CẤU TRÚC MẠNG NƠ-RON BÊN TRONG FILE NHỊ PHÂN ONNX INT8")
    print("=" * 76)
    print(f"  File thực thi : {onnx_path}")
    print(f"  Kích thước    : {onnx_path.stat().st_size / (1024 * 1024):.2f} MB ({onnx_path.stat().st_size:,} bytes)")
    print(f"  Mã băm SHA256 : {sha256}")
    print(f"  Tổng số Node  : {len(model.graph.node)} phép toán Tensor trong đồ thị ONNX")
    print(
        "  Các toán tử lượng tử hóa Int8 thật trong mạng: "
        f"MatMulInteger={op_counts.get('MatMulInteger', 0)}, "
        f"DynamicQuantizeLinear={op_counts.get('DynamicQuantizeLinear', 0)}, "
        f"Softmax={op_counts.get('Softmax', 0)}"
    )


def live_recompute_metrics(engine: MicroBertOnnxNLU) -> None:
    """Chạy suy luận thật 100% qua ONNX Runtime trên toàn bộ test.jsonl & test_human.jsonl ngay tại chỗ."""
    print("\n" + "=" * 76)
    print("2. CHẤM ĐIỂM LẠI TRỰC TIẾP TRÊN FILE ONNX INT8 (KHÔNG ĐỌC SỐ LIỆU LƯU SẴN)")
    print("=" * 76)

    for split_name in ("test.jsonl", "test_human.jsonl"):
        path = DATA_DIR / split_name
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

        gold_i: List[int] = []
        pred_i: List[int] = []
        gold_s: List[List[str]] = []
        pred_s: List[List[str]] = []

        t0 = time.perf_counter()
        for r in rows:
            out = engine.predict(str(r["text"]), apply_threshold=True)
            gold_i.append(INTENT_TO_ID[str(r["intent"])])
            pred_i.append(INTENT_TO_ID[str(out["intent"])])
            gold_s.append(list(r["bio_tags"]))
            pred_s.append(list(out["bio_tags"]))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        acc = accuracy_score(gold_i, pred_i) * 100.0
        macro_f1 = f1_score(gold_i, pred_i, average="macro", zero_division=0) * 100.0
        slot_f1 = seqeval_f1_score(gold_s, pred_s, zero_division=0) * 100.0
        oos_f1 = f1_score(
            [1 if g == OOS_ID else 0 for g in gold_i],
            [1 if p == OOS_ID else 0 for p in pred_i],
            zero_division=0,
        ) * 100.0

        print(
            f"  [{split_name:<16}] {len(rows):3d} câu chạy hết {elapsed_ms:6.1f} ms "
            f"({elapsed_ms / len(rows):.2f} ms/câu) -> "
            f"Acc={acc:.2f}% | Macro-F1={macro_f1:.2f}% | Slot-F1={slot_f1:.2f}% | OOS-F1={oos_f1:.2f}%"
        )


def predict_with_top3_logits(engine: MicroBertOnnxNLU, text: str) -> Dict[str, object]:
    """Hiển thị trực tiếp phân phối xác suất Softmax Top-3 từ vector intent_logits [1, 20] của ONNX."""
    t0 = time.perf_counter()
    words = engine.preprocess_tokens(text)
    if not words:
        return {"empty": True}

    input_ids, attn_mask, _, _ = encode_words_with_spm(engine.sp, words, max_seq_len=engine.max_seq_len)
    intent_logits, _ = engine.session.run(
        ["intent_logits", "slot_logits"],
        {
            "input_ids": np.array([input_ids], dtype=np.int64),
            "attention_mask": np.array([attn_mask], dtype=np.int64),
        },
    )
    probs = engine._softmax_1d(intent_logits[0])
    top3_ids = np.argsort(probs)[::-1][:3]
    top3 = [(ID_TO_INTENT[int(i)], round(float(probs[int(i)]), 4), round(float(intent_logits[0, int(i)]), 3)) for i in top3_ids]

    full_pred = engine.predict(text)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "subword_pieces": [engine.sp.id_to_piece(int(i)) for i in input_ids],
        "top3": top3,
        "prediction": full_pred,
        "latency_ms": round(latency_ms, 2),
    }


def configure_windows_utf8_console() -> None:
    """Bật mã hóa UTF-8 (CP65001) cho cả bàn phím gõ UniKey (stdin) và màn hình (stdout) trên Windows."""
    if os.name == "nt":
        ctypes.windll.kernel32.SetConsoleCP(65001)
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def print_single_prediction(engine: MicroBertOnnxNLU, user_text: str) -> None:
    info = predict_with_top3_logits(engine, user_text)
    if info.get("empty"):
        return

    pred = info["prediction"]  # type: ignore[assignment]
    print(f"  - Câu đầu vào      : {user_text}")
    print(f"  - Tách Subword BPE : {info['subword_pieces']}")
    print("  - Top-3 Xác suất Mạng Nơ-ron (Intent | Softmax | Raw Logit):")
    for rank, (iname, prob, logit_val) in enumerate(info["top3"], start=1):  # type: ignore[arg-type]
        print(f"      #{rank}: {iname:<22} prob={prob:.4f}  (logit={logit_val:+.3f})")
    token_tag_pairs = " ".join(
        f"{tok}[{tag}]" for tok, tag in zip(pred["tokens"], pred["bio_tags"])  # type: ignore[index]
    )
    print(f"  - Gán nhãn BIO     : {token_tag_pairs}")
    print(
        f"  - Kết luận cuối    : intent='{pred['intent']}' | "  # type: ignore[index]
        f"slots={pred['slots']} | ({info['latency_ms']} ms)"  # type: ignore[index]
    )


def interactive_loop(engine: MicroBertOnnxNLU) -> None:
    print("\n" + "=" * 76)
    print("3. CHẾ ĐỘ GÕ CÂU BẤT KỲ DO BẠN TỰ NGHĨ RA (Chỉ thoát khi gõ 'q' rồi Enter)")
    print("   Màn hình sẽ in cả Subword BPE, Logits thô, Top-3 Softmax và nhãn BIO từng từ!")
    print("=" * 76)

    while True:
        try:
            print("\nNhập câu thử nghiệm (hoặc 'q' để thoát) > ", end="", flush=True)
            raw_line = sys.stdin.readline()
        except KeyboardInterrupt:
            print("\nĐã thoát chế độ thử nghiệm.")
            break

        if raw_line == "":  # EOF thật (Ctrl+Z)
            break

        user_text = raw_line.strip()
        if not user_text:
            # Bỏ qua phím Enter trống (khi copy-paste lệnh có sẵn dấu xuống dòng), không thoát nhầm!
            continue
        if user_text.lower() in ("q", "quit", "exit"):
            print("Đã thoát chế độ thử nghiệm.")
            break

        print_single_prediction(engine, user_text)


DEMO_SENTENCES = [
    "Bật đèn phòng khách lên giúp mình!",
    "Chỉnh quạt phòng ngủ lên mức 2.",
    "Mở khóa cửa chính?",
    "Đặt báo thức lúc 06:30 hàng ngày.",
    "Trời hôm nay nóng bức quá",
    "Bật điều hòa phòng khách xuống 24 độ",
]


def run_demo_suite(engine: MicroBertOnnxNLU) -> None:
    print("\n" + "=" * 76)
    print("3. BỘ 6 CÂU DEMO KIỂM THỬ NHANH TRÊN CPU (GỒM CẢ DẤU CÂU, 06:30 & BẪY OOS)")
    print("=" * 76)
    for sent in DEMO_SENTENCES:
        res = engine.predict(sent)
        print(
            f"  {sent:<40} -> intent={res['intent']:<16} "
            f"conf={res['confidence']:<6} slots={res['slots']}"
        )
    t0 = time.perf_counter()
    for _ in range(100):
        engine.predict(DEMO_SENTENCES[0])
    avg_ms = (time.perf_counter() - t0) * 10.0
    print("-" * 76)
    print(f"  Tốc độ suy luận trung bình (100 lượt lặp trên CPU): {avg_ms:.2f} ms/câu")


def main() -> int:
    configure_windows_utf8_console()
    parser = argparse.ArgumentParser(description="Kiểm chứng trực tiếp mạng nơ-ron MicroBERT ONNX Int8.")
    parser.add_argument("--no-interactive", action="store_true", help="Chạy kiểm chứng tự động rồi thoát.")
    parser.add_argument("--demo", action="store_true", help="Chạy bộ 6 câu demo mẫu và đo tốc độ CPU.")
    parser.add_argument("--text", type=str, default=None, help="Dự đoán nhanh 1 câu truyền thẳng trên dòng lệnh.")
    args = parser.parse_args()

    inspect_onnx_graph(DEFAULT_ONNX_INT8)
    engine = MicroBertOnnxNLU(onnx_path=DEFAULT_ONNX_INT8)
    live_recompute_metrics(engine)

    if args.demo:
        run_demo_suite(engine)
        return 0

    if args.text:
        print("\n" + "=" * 76)
        print("3. KẾT QUẢ SUY LUẬN CÂU TRUYỀN TỪ THAM SỐ --text")
        print("=" * 76)
        print_single_prediction(engine, args.text)
        return 0

    if not args.no_interactive:
        interactive_loop(engine)
    return 0


if __name__ == "__main__":
    sys.exit(main())

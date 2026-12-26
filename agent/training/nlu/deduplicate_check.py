"""Kiểm tra nghiêm ngặt 0% trùng câu, 0% trùng template_id, tính hợp lệ BIO và quy mô OOS / test_human.

Cách chạy từ thư mục gốc dự án (DoD Giai đoạn 3.1):
    python -m agent.training.nlu.deduplicate_check
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re
import sys
from typing import Dict, List, Set

from agent.nlu_labels import INTENT_LABELS, INTENT_TO_ID, validate_bio_sequence

DATA_DIR = Path(__file__).resolve().parent / "data"
SPLIT_FILES = {
    "train": DATA_DIR / "train.jsonl",
    "val": DATA_DIR / "val.jsonl",
    "test": DATA_DIR / "test.jsonl",
    "test_human": DATA_DIR / "test_human.jsonl",
}


def normalize_text(text: str) -> str:
    cleaned = text.lower().strip()
    cleaned = re.sub(r"[.,!?;:\"'`~()\[\]{}]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def main() -> int:
    print("=" * 74)
    print("KIỂM TRA CHỐNG RÒ RỈ DỮ LIỆU NLU (0% TRÙNG CÂU & 0% TRÙNG TEMPLATE_ID)")
    print("=" * 74)

    split_records: Dict[str, List[Dict[str, object]]] = {}
    split_texts: Dict[str, Set[str]] = {}
    split_templates: Dict[str, Set[str]] = {}
    errors: List[str] = []

    for split_name, path in SPLIT_FILES.items():
        if not path.exists():
            errors.append(f"Thiếu file dữ liệu bắt buộc: {path}")
            continue

        rows: List[Dict[str, object]] = []
        norm_texts: Set[str] = set()
        templates: Set[str] = set()

        for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            obj = json.loads(raw)
            rows.append(obj)

            text = str(obj.get("text", "")).strip()
            tokens = list(obj.get("tokens", []))
            bio_tags = list(obj.get("bio_tags", []))
            intent = str(obj.get("intent", ""))
            template_id = str(obj.get("template_id", "")).strip()

            if intent not in INTENT_TO_ID:
                errors.append(f"[{split_name}:{line_no}] Intent không hợp lệ: '{intent}'")
            if not template_id:
                errors.append(f"[{split_name}:{line_no}] Thiếu trường template_id")
            if " ".join(tokens) != text:
                errors.append(f"[{split_name}:{line_no}] ' '.join(tokens) không khớp text: '{text}'")

            ok, bio_msg = validate_bio_sequence(tokens, bio_tags)
            if not ok:
                errors.append(f"[{split_name}:{line_no}] {bio_msg}")

            norm = normalize_text(text)
            if norm in norm_texts:
                errors.append(f"[{split_name}:{line_no}] Trùng lặp câu nội bộ trong '{split_name}': '{text}'")
            norm_texts.add(norm)
            templates.add(template_id)

        split_records[split_name] = rows
        split_texts[split_name] = norm_texts
        split_templates[split_name] = templates

    if errors:
        for err in errors[:20]:
            print(f"[FAIL] {err}")
        return 1

    # 1. Kiểm tra chéo 0% trùng câu và 0% trùng template_id giữa mọi cặp tập dữ liệu
    for s1, s2 in combinations(SPLIT_FILES.keys(), 2):
        overlap_texts = split_texts[s1] & split_texts[s2]
        if overlap_texts:
            sample_dup = next(iter(overlap_texts))
            errors.append(
                f"Phát hiện {len(overlap_texts)} câu trùng giữa '{s1}' và '{s2}' (ví dụ: '{sample_dup}')"
            )

        overlap_tpls = split_templates[s1] & split_templates[s2]
        if overlap_tpls:
            sample_tpl = next(iter(overlap_tpls))
            errors.append(
                f"Phát hiện {len(overlap_tpls)} template_id rò rỉ giữa '{s1}' và '{s2}' (ví dụ: '{sample_tpl}')"
            )

    # 2. Kiểm tra quy mô tập test_human.jsonl >= 200 câu thật độc lập
    n_human = len(split_records["test_human"])
    if n_human < 200:
        errors.append(f"test_human.jsonl chỉ có {n_human} câu (yêu cầu tối thiểu >= 200 câu).")

    # 3. Kiểm tra phân bố đủ 20 intents và số lượng out_of_scope >= 150 câu phân bổ vào cả 4 tập
    total_oos = 0
    for split_name, rows in split_records.items():
        counts = Counter(str(r["intent"]) for r in rows)
        missing_intents = [label for label in INTENT_LABELS if counts.get(label, 0) == 0]
        if missing_intents:
            errors.append(f"Tập '{split_name}' bị thiếu các intent: {missing_intents}")

        oos_in_split = counts.get("out_of_scope", 0)
        total_oos += oos_in_split
        if oos_in_split < 15:
            errors.append(f"Tập '{split_name}' có quá ít mẫu out_of_scope ({oos_in_split}).")

        print(
            f"  - {split_name:<10}: {len(rows):4d} câu | "
            f"{len(split_templates[split_name]):3d} templates | "
            f"out_of_scope={oos_in_split:3d} | đủ {len(INTENT_LABELS)}/20 intents"
        )

    if total_oos < 150:
        errors.append(f"Tổng số câu out_of_scope toàn bộ chỉ có {total_oos} (yêu cầu >= 150).")

    print("-" * 74)
    if errors:
        for err in errors:
            print(f"[FAIL] {err}")
        print("KẾT QUẢ DEDUPLICATE CHECK: FAIL")
        return 1

    print("[PASS] 0.00% trùng câu nội bộ và 0.00% trùng câu giữa (train, val, test, test_human).")
    print("[PASS] 0.00% rò rỉ template_id giữa (train, val, test, test_human).")
    print(f"[PASS] Tập test_human.jsonl đạt {n_human} câu (>= 200 câu yêu cầu).")
    print(f"[PASS] Tổng mẫu out_of_scope thực tế đạt {total_oos} câu phân bổ đều cả 4 tập.")
    print("[PASS] 100% chuỗi nhãn BIO hợp chuẩn IOB2.")
    print("=" * 74)
    print("KẾT QUẢ DEDUPLICATE CHECK: PASS 100%")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())

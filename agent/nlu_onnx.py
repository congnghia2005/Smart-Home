"""Xuất MicroBERT sang ONNX (FP32 + Lượng tử hóa Int8) và bộ suy luận CPU siêu nhẹ (< 2ms).

QUY TẮC BẤT KHẢ XÂM PHẠM:
- Thuộc package agent/ -> TUYỆT ĐỐI KHÔNG import bất kỳ module nào từ backend/.

Cách chạy xuất ONNX độc lập từ thư mục gốc (sau khi đã train checkpoint):
    python -m agent.nlu_onnx
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import sentencepiece as spm
import torch

from agent.nlu_labels import (
    ID_TO_INTENT,
    ID_TO_SLOT,
    extract_slots_dict,
)
from agent.training.nlu.micro_bert_model import (
    MicroBertConfig,
    MicroBertJointModel,
    encode_words_with_spm,
)

MODEL_DIR = Path(__file__).resolve().parent / "model"
DEFAULT_CHECKPOINT_PT = MODEL_DIR / "micro_bert_best.pt"
DEFAULT_SPM_MODEL = MODEL_DIR / "micro_bert_spm.model"
DEFAULT_ONNX_FP32 = MODEL_DIR / "micro_bert.onnx"
DEFAULT_ONNX_INT8 = MODEL_DIR / "micro_bert_int8.onnx"
DEFAULT_METADATA_JSON = MODEL_DIR / "nlu_metadata.json"


def repair_iob2_sequence(tags: List[str]) -> List[str]:
    """Đảm bảo chuỗi BIO dự đoán luôn tuân thủ chuẩn IOB2 (sửa I-X mồ côi đầu cụm thành B-X)."""
    fixed: List[str] = []
    prev_type: Optional[str] = None
    for tag in tags:
        if tag == "O":
            fixed.append("O")
            prev_type = None
        elif tag.startswith("B-"):
            curr = tag[2:]
            fixed.append(tag)
            prev_type = curr
        elif tag.startswith("I-"):
            curr = tag[2:]
            if prev_type == curr:
                fixed.append(tag)
            else:
                fixed.append(f"B-{curr}")
                prev_type = curr
        else:
            fixed.append("O")
            prev_type = None
    return fixed


def export_microbert_to_onnx(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PT,
    onnx_fp32_path: Path = DEFAULT_ONNX_FP32,
    onnx_int8_path: Path = DEFAULT_ONNX_INT8,
) -> Dict[str, float]:
    """Export MicroBERT PyTorch sang micro_bert.onnx (FP32) và micro_bert_int8.onnx (Int8)."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint PyTorch '{checkpoint_path}'. Hãy chạy train trước."
        )

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = MicroBertConfig(**ckpt["config"])
    model = MicroBertJointModel(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    onnx_fp32_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_ids = torch.randint(0, cfg.vocab_size, (1, 16), dtype=torch.long)
    dummy_mask = torch.ones((1, 16), dtype=torch.long)

    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_ids, dummy_mask),
            str(onnx_fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["intent_logits", "slot_logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "intent_logits": {0: "batch_size"},
                "slot_logits": {0: "batch_size", 1: "seq_len"},
            },
            opset_version=17,
            do_constant_folding=True,
        )

    onnx_model = onnx.load(str(onnx_fp32_path))
    onnx.checker.check_model(onnx_model)

    quantize_dynamic(
        model_input=str(onnx_fp32_path),
        model_output=str(onnx_int8_path),
        weight_type=QuantType.QInt8,
    )

    fp32_mb = onnx_fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = onnx_int8_path.stat().st_size / (1024 * 1024)
    print(f"[ONNX EXPORT] Đã xuất thành công: {onnx_fp32_path.name} ({fp32_mb:.2f} MB)")
    print(f"[ONNX INT8]   Đã lượng tử hóa Int8: {onnx_int8_path.name} ({int8_mb:.2f} MB)")
    return {"fp32_mb": fp32_mb, "int8_mb": int8_mb}


class MicroBertOnnxNLU:
    """Bộ suy luận NLU chạy trực tiếp micro_bert_int8.onnx trên CPU với ngưỡng NLU_THRESHOLD đã hiệu chỉnh."""

    def __init__(
        self,
        onnx_path: Path = DEFAULT_ONNX_INT8,
        spm_path: Path = DEFAULT_SPM_MODEL,
        metadata_path: Path = DEFAULT_METADATA_JSON,
        threshold_override: Optional[float] = None,
    ) -> None:
        if not onnx_path.exists():
            raise FileNotFoundError(f"Chưa có file model ONNX: {onnx_path}")
        if not spm_path.exists():
            raise FileNotFoundError(f"Chưa có file SentencePiece: {spm_path}")

        self.onnx_path = onnx_path
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(str(spm_path))

        self.max_seq_len = 64
        self.threshold = 0.65
        if metadata_path.exists():
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.max_seq_len = int(meta.get("max_seq_len", 64))
            self.threshold = float(meta.get("calibrated_threshold", 0.65))

        if threshold_override is not None:
            self.threshold = float(threshold_override)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    @staticmethod
    def _softmax_1d(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits)
        exps = np.exp(shifted)
        return exps / np.sum(exps)

    @staticmethod
    def preprocess_tokens(text: str) -> List[str]:
        """Chuẩn hóa chữ thường, đổi dạng gõ tắt '06:30' / '6h30' / '22h' sang '6 giờ 30' / '22 giờ' và gọt dấu câu."""
        norm = text.strip().lower()
        norm = re.sub(
            r"\b([01]?\d|2[0-3])[:h]([0-5]\d)\b",
            lambda m: f"{int(m.group(1))} giờ" if int(m.group(2)) == 0 else f"{int(m.group(1))} giờ {int(m.group(2))}",
            norm,
        )
        norm = re.sub(
            r"\b([01]?\d|2[0-3])h\b",
            lambda m: f"{int(m.group(1))} giờ",
            norm,
        )
        cleaned_words: List[str] = []
        for raw_w in norm.split():
            w = raw_w.strip(".,!?;:\"'`~()[]{}")
            if w:
                cleaned_words.append(w)
        return cleaned_words

    def predict(self, text: str, apply_threshold: bool = True) -> Dict[str, Any]:
        """Dự đoán intent, độ tự tin, chuỗi nhãn BIO và từ điển slots cho một câu tiếng Việt."""
        words = self.preprocess_tokens(text)
        if not words:
            return {
                "intent": "out_of_scope",
                "raw_intent": "out_of_scope",
                "confidence": 0.0,
                "tokens": [],
                "bio_tags": [],
                "slots": {},
            }

        input_ids, attn_mask, _, word_positions = encode_words_with_spm(
            self.sp,
            words,
            max_seq_len=self.max_seq_len,
        )

        ids_arr = np.array([input_ids], dtype=np.int64)
        mask_arr = np.array([attn_mask], dtype=np.int64)

        intent_logits, slot_logits = self.session.run(
            ["intent_logits", "slot_logits"],
            {"input_ids": ids_arr, "attention_mask": mask_arr},
        )

        probs = self._softmax_1d(intent_logits[0])
        pred_intent_id = int(np.argmax(probs))
        confidence = float(probs[pred_intent_id])
        raw_intent = ID_TO_INTENT[pred_intent_id]

        final_intent = raw_intent
        if apply_threshold and confidence < self.threshold:
            final_intent = "out_of_scope"

        raw_tags: List[str] = []
        for idx in range(len(words)):
            if idx < len(word_positions):
                pos = word_positions[idx]
                slot_id = int(np.argmax(slot_logits[0, pos]))
                raw_tags.append(ID_TO_SLOT[slot_id])
            else:
                raw_tags.append("O")

        bio_tags = repair_iob2_sequence(raw_tags) if final_intent != "out_of_scope" else ["O"] * len(words)
        slots = extract_slots_dict(words, bio_tags)
        return {
            "intent": final_intent,
            "raw_intent": raw_intent,
            "confidence": round(confidence, 4),
            "tokens": words,
            "bio_tags": bio_tags,
            "slots": slots,
        }


def main() -> int:
    sizes = export_microbert_to_onnx()
    engine = MicroBertOnnxNLU()
    sample = engine.predict("bật đèn phòng khách lên giúp mình")
    print(f"[SMOKE TEST INT8] Sizes={sizes} | Output={sample}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

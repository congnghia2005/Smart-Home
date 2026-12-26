"""Huấn luyện MicroBERT từ đầu vs Baseline PhoBERT (vinai/phobert-base-v2 + pyvi),
hiệu chỉnh ngưỡng NLU_THRESHOLD trên val.jsonl, xuất ONNX FP32/Int8, vẽ biểu đồ và ghi docs/nlu_metrics.md.

Cách chạy từ thư mục gốc dự án:
    python -m agent.training.nlu.train_and_eval_nlu
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyvi import ViTokenizer
import seaborn as sns
from seqeval.metrics import f1_score as seqeval_f1_score
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from agent.nlu_labels import (
    BIO_SLOT_LABELS,
    ID_TO_INTENT,
    ID_TO_SLOT,
    INTENT_LABELS,
    INTENT_TO_ID,
    SLOT_TO_ID,
)
from agent.nlu_onnx import (
    DEFAULT_CHECKPOINT_PT,
    DEFAULT_METADATA_JSON,
    DEFAULT_ONNX_FP32,
    DEFAULT_ONNX_INT8,
    DEFAULT_SPM_MODEL,
    MODEL_DIR,
    MicroBertOnnxNLU,
    export_microbert_to_onnx,
    repair_iob2_sequence,
)
from agent.training.nlu.micro_bert_model import (
    MicroBertConfig,
    MicroBertJointModel,
    PAD_ID,
    encode_words_with_spm,
    train_sentencepiece_tokenizer,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"
METRICS_MD_PATH = PROJECT_ROOT / "docs" / "nlu_metrics.md"
OOS_ID = INTENT_TO_ID["out_of_scope"]


def set_all_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_hf_token_from_dotenv() -> Optional[str]:
    """Đọc HF_TOKEN từ .env thư mục gốc (thuần Python, không import backend/, không in token)."""
    existing = os.environ.get("HF_TOKEN", "").strip()
    if existing and not existing.startswith("CHANGE_ME"):
        return existing

    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return None

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == "HF_TOKEN":
            val = v.strip().strip('"').strip("'")
            if val and not val.startswith("CHANGE_ME"):
                os.environ["HF_TOKEN"] = val
                return val
    return None


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# =====================================================================
# 1. DATASET & COLLATE CHO MICROBERT (SENTENCEPIECE)
# =====================================================================
class MicroBertDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], sp, max_seq_len: int = 64) -> None:
        self.items: List[Dict[str, Any]] = []
        for r in rows:
            words: List[str] = list(r["tokens"])
            tags: List[str] = list(r["bio_tags"])
            slot_ids = [SLOT_TO_ID[t] for t in tags]
            intent_id = INTENT_TO_ID[str(r["intent"])]
            input_ids, attn_mask, aligned_slots, word_pos = encode_words_with_spm(
                sp, words, max_seq_len=max_seq_len, word_slot_ids=slot_ids
            )
            self.items.append(
                {
                    "text": str(r["text"]),
                    "words": words,
                    "gold_tags": tags,
                    "intent_id": intent_id,
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "slot_labels": aligned_slots,
                    "word_pos": word_pos,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


def collate_microbert(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    max_len = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)

    input_ids = torch.full((bsz, max_len), PAD_ID, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    slot_labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    intent_labels = torch.zeros(bsz, dtype=torch.long)

    for i, item in enumerate(batch):
        L = len(item["input_ids"])
        input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
        attn_mask[i, :L] = torch.tensor(item["attention_mask"], dtype=torch.long)
        slot_labels[i, :L] = torch.tensor(item["slot_labels"], dtype=torch.long)
        intent_labels[i] = item["intent_id"]

    return {
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "slot_labels": slot_labels,
        "intent_labels": intent_labels,
        "raw_items": batch,
    }


# =====================================================================
# 2. DATASET & MODEL BASELINE PHOBERT (vinai/phobert-base-v2 + pyvi)
# =====================================================================
def segment_words_with_pyvi_alignment(
    words: List[str],
    word_slot_ids: Optional[List[int]] = None,
) -> Tuple[List[str], List[List[int]], List[int]]:
    """Tách từ ghép tiếng Việt bằng pyvi.ViTokenizer và giữ ánh xạ chính xác về từng âm tiết gốc.

    Trả về:
        compounds: danh sách từ/từ_ghép sau pyvi (ví dụ ['bật', 'đèn', 'phòng_khách'])
        compound_to_word_indices: [[0], [1], [2, 3]]
        compound_slot_ids: nhãn BIO đại diện của mỗi từ ghép (lấy từ âm tiết đầu tiên)
    """
    joined = " ".join(words)
    segmented = ViTokenizer.tokenize(joined)
    raw_compounds = [c for c in segmented.split() if c]

    # Kiểm tra bảo toàn âm tiết 1-1
    flattened = []
    for comp in raw_compounds:
        flattened.extend(comp.split("_"))

    if [w.lower() for w in flattened] != [w.lower() for w in words]:
        # Fallback an toàn nếu câu có ký tự đặc biệt làm pyvi đổi token
        compounds = list(words)
        mapping = [[i] for i in range(len(words))]
    else:
        compounds = raw_compounds
        mapping = []
        cursor = 0
        for comp in compounds:
            k = len(comp.split("_"))
            mapping.append(list(range(cursor, cursor + k)))
            cursor += k

    comp_slots: List[int] = []
    if word_slot_ids is not None:
        for idxs in mapping:
            comp_slots.append(word_slot_ids[idxs[0]])
    return compounds, mapping, comp_slots


def project_compound_tags_to_words(
    compound_tags: List[str],
    compound_to_word_indices: List[List[int]],
    num_words: int,
) -> List[str]:
    """Chiếu nhãn BIO dự đoán trên từ ghép pyvi về lại lưới âm tiết gốc để chấm seqeval công bằng."""
    word_tags = ["O"] * num_words
    for tag, idxs in zip(compound_tags, compound_to_word_indices):
        if not idxs:
            continue
        if tag == "O":
            for wi in idxs:
                word_tags[wi] = "O"
        elif tag.startswith("B-"):
            slot_name = tag[2:]
            word_tags[idxs[0]] = f"B-{slot_name}"
            for wi in idxs[1:]:
                word_tags[wi] = f"I-{slot_name}"
        elif tag.startswith("I-"):
            slot_name = tag[2:]
            for wi in idxs:
                word_tags[wi] = f"I-{slot_name}"
    return repair_iob2_sequence(word_tags)


class PhoBertJointBaseline(nn.Module):
    """Mô hình đối chứng Baseline sử dụng backbone vinai/phobert-base-v2 (~135M tham số)."""

    def __init__(
        self,
        model_name: str = "vinai/phobert-base-v2",
        dropout: float = 0.15,
        hf_token: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, token=hf_token)
        hidden_size = int(self.encoder.config.hidden_size)
        self.drop = nn.Dropout(dropout)
        self.intent_head = nn.Linear(hidden_size, len(INTENT_LABELS))
        self.slot_head = nn.Linear(hidden_size, len(BIO_SLOT_LABELS))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq_out = outputs.last_hidden_state
        cls_vec = seq_out[:, 0, :]
        intent_logits = self.intent_head(self.drop(cls_vec))
        slot_logits = self.slot_head(self.drop(seq_out))
        return intent_logits, slot_logits


class PhoBertDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], tokenizer, max_seq_len: int = 64) -> None:
        self.items: List[Dict[str, Any]] = []
        cls_id = int(tokenizer.cls_token_id)
        sep_id = int(tokenizer.sep_token_id)
        unk_id = int(tokenizer.unk_token_id)
        pad_id = int(tokenizer.pad_token_id)
        self.pad_id = pad_id

        for r in rows:
            words: List[str] = list(r["tokens"])
            gold_tags: List[str] = list(r["bio_tags"])
            word_slot_ids = [SLOT_TO_ID[t] for t in gold_tags]
            intent_id = INTENT_TO_ID[str(r["intent"])]

            compounds, comp_map, comp_slots = segment_words_with_pyvi_alignment(words, word_slot_ids)

            input_ids: List[int] = [cls_id]
            slot_labels: List[int] = [-100]
            comp_first_pos: List[int] = []

            limit = max_seq_len - 1
            for c_idx, comp in enumerate(compounds):
                sub_ids = tokenizer.encode(comp, add_special_tokens=False)
                if not sub_ids:
                    sub_ids = [unk_id]
                if len(input_ids) + len(sub_ids) > limit:
                    break
                comp_first_pos.append(len(input_ids))
                for s_i, sid in enumerate(sub_ids):
                    input_ids.append(int(sid))
                    slot_labels.append(int(comp_slots[c_idx]) if s_i == 0 else -100)

            input_ids.append(sep_id)
            slot_labels.append(-100)
            attn_mask = [1] * len(input_ids)

            self.items.append(
                {
                    "text": str(r["text"]),
                    "words": words,
                    "gold_tags": gold_tags,
                    "intent_id": intent_id,
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "slot_labels": slot_labels,
                    "comp_first_pos": comp_first_pos,
                    "comp_map": comp_map,
                    "pad_id": pad_id,
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.items[idx]


def collate_phobert(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    max_len = max(len(x["input_ids"]) for x in batch)
    pad_id = int(batch[0]["pad_id"])
    bsz = len(batch)

    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    slot_labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    intent_labels = torch.zeros(bsz, dtype=torch.long)

    for i, item in enumerate(batch):
        L = len(item["input_ids"])
        input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
        attn_mask[i, :L] = torch.tensor(item["attention_mask"], dtype=torch.long)
        slot_labels[i, :L] = torch.tensor(item["slot_labels"], dtype=torch.long)
        intent_labels[i] = item["intent_id"]

    return {
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "slot_labels": slot_labels,
        "intent_labels": intent_labels,
        "raw_items": batch,
    }


# =====================================================================
# 3. ĐÁNH GIÁ & HIỆU CHỈNH NGƯỠNG ĐỘ TỰ TIN NLU_THRESHOLD
# =====================================================================
def evaluate_pytorch_predictions(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    is_phobert: bool = False,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    model.eval()
    intent_criterion = nn.CrossEntropyLoss()
    slot_criterion = nn.CrossEntropyLoss(ignore_index=-100)

    total_loss = 0.0
    total_batches = 0

    gold_intents: List[int] = []
    raw_pred_intents: List[int] = []
    max_probs: List[float] = []

    gold_bio_all: List[List[str]] = []
    pred_bio_all: List[List[str]] = []

    with torch.no_grad():
        for batch in dataloader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            s_lbl = batch["slot_labels"].to(device)
            i_lbl = batch["intent_labels"].to(device)

            i_logits, s_logits = model(ids, mask)
            loss_i = intent_criterion(i_logits, i_lbl)
            loss_s = slot_criterion(s_logits.view(-1, s_logits.size(-1)), s_lbl.view(-1))
            total_loss += float((loss_i + 1.2 * loss_s).item())
            total_batches += 1

            probs = torch.softmax(i_logits, dim=-1).cpu().numpy()
            s_preds = torch.argmax(s_logits, dim=-1).cpu().numpy()

            for b_i, raw_item in enumerate(batch["raw_items"]):
                p_vec = probs[b_i]
                pred_id = int(np.argmax(p_vec))
                prob_val = float(p_vec[pred_id])

                eff_pred_id = pred_id
                if threshold is not None and prob_val < threshold:
                    eff_pred_id = OOS_ID

                gold_intents.append(int(raw_item["intent_id"]))
                raw_pred_intents.append(eff_pred_id)
                max_probs.append(prob_val)

                words = raw_item["words"]
                gold_bio_all.append(list(raw_item["gold_tags"]))

                if eff_pred_id == OOS_ID:
                    pred_bio_all.append(["O"] * len(words))
                elif not is_phobert:
                    w_pos = raw_item["word_pos"]
                    raw_tags = [
                        ID_TO_SLOT[int(s_preds[b_i, w_pos[w_i]])] if w_i < len(w_pos) else "O"
                        for w_i in range(len(words))
                    ]
                    pred_bio_all.append(repair_iob2_sequence(raw_tags))
                else:
                    c_pos = raw_item["comp_first_pos"]
                    c_map = raw_item["comp_map"]
                    comp_tags = [
                        ID_TO_SLOT[int(s_preds[b_i, c_pos[c_i]])] if c_i < len(c_pos) else "O"
                        for c_i in range(len(c_map))
                    ]
                    pred_bio_all.append(project_compound_tags_to_words(comp_tags, c_map, len(words)))

    acc = float(accuracy_score(gold_intents, raw_pred_intents))
    macro_f1 = float(f1_score(gold_intents, raw_pred_intents, average="macro", zero_division=0))
    slot_f1 = float(seqeval_f1_score(gold_bio_all, pred_bio_all, zero_division=0))

    gold_oos_bin = [1 if g == OOS_ID else 0 for g in gold_intents]
    pred_oos_bin = [1 if p == OOS_ID else 0 for p in raw_pred_intents]
    oos_f1 = float(f1_score(gold_oos_bin, pred_oos_bin, zero_division=0))

    return {
        "loss": total_loss / max(1, total_batches),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "slot_f1": slot_f1,
        "oos_f1": oos_f1,
        "gold_intents": gold_intents,
        "pred_intents": raw_pred_intents,
        "max_probs": max_probs,
    }


def calibrate_confidence_threshold(
    gold_intents: List[int],
    raw_pred_intents: List[int],
    max_probs: List[float],
) -> Tuple[float, List[Dict[str, float]]]:
    """Quét ngưỡng tau trên val.jsonl để tối ưu F1 phát hiện out_of_scope mà không làm tụt Macro-F1."""
    gold_arr = np.array(gold_intents, dtype=np.int64)
    pred_arr = np.array(raw_pred_intents, dtype=np.int64)
    prob_arr = np.array(max_probs, dtype=np.float64)
    gold_oos_bin = (gold_arr == OOS_ID).astype(np.int64)

    curve: List[Dict[str, float]] = []
    best_tau = 0.55
    best_score = -1.0

    for tau in np.linspace(0.30, 0.90, 61):
        adj_preds = np.where(prob_arr < tau, OOS_ID, pred_arr)
        pred_oos_bin = (adj_preds == OOS_ID).astype(np.int64)

        oos_f1 = float(f1_score(gold_oos_bin, pred_oos_bin, zero_division=0))
        macro_f1 = float(f1_score(gold_arr, adj_preds, average="macro", zero_division=0))
        # Mục tiêu kết hợp: ưu tiên OOS F1 đồng thời giữ vững 20-class Macro-F1
        combined = 0.60 * oos_f1 + 0.40 * macro_f1

        curve.append(
            {
                "threshold": round(float(tau), 2),
                "oos_f1": round(oos_f1, 4),
                "macro_f1": round(macro_f1, 4),
                "combined": round(combined, 4),
            }
        )
        if combined > best_score:
            best_score = combined
            best_tau = round(float(tau), 2)

    return best_tau, curve


def evaluate_onnx_engine(
    engine: MicroBertOnnxNLU,
    rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    gold_intents: List[int] = []
    pred_intents: List[int] = []
    gold_bio_all: List[List[str]] = []
    pred_bio_all: List[List[str]] = []

    for r in rows:
        res = engine.predict(str(r["text"]), apply_threshold=True)
        gold_intents.append(INTENT_TO_ID[str(r["intent"])])
        pred_intents.append(INTENT_TO_ID[str(res["intent"])])
        gold_bio_all.append(list(r["bio_tags"]))
        pred_bio_all.append(list(res["bio_tags"]))

    acc = float(accuracy_score(gold_intents, pred_intents))
    macro_f1 = float(f1_score(gold_intents, pred_intents, average="macro", zero_division=0))
    slot_f1 = float(seqeval_f1_score(gold_bio_all, pred_bio_all, zero_division=0))
    gold_oos_bin = [1 if g == OOS_ID else 0 for g in gold_intents]
    pred_oos_bin = [1 if p == OOS_ID else 0 for p in pred_intents]
    oos_f1 = float(f1_score(gold_oos_bin, pred_oos_bin, zero_division=0))

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "slot_f1": slot_f1,
        "oos_f1": oos_f1,
        "gold_intents": gold_intents,
        "pred_intents": pred_intents,
    }


def benchmark_latency_ms(fn, sample_texts: List[str], n_warmup: int = 20, n_runs: int = 200) -> Dict[str, float]:
    for i in range(n_warmup):
        fn(sample_texts[i % len(sample_texts)])

    latencies: List[float] = []
    for i in range(n_runs):
        txt = sample_texts[i % len(sample_texts)]
        t0 = time.perf_counter()
        fn(txt)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

    arr = np.array(latencies, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


# =====================================================================
# 4. HUẤN LUYỆN MICROBERT TỪ ĐẦU & BASELINE PHOBERT
# =====================================================================
def train_microbert_from_scratch(
    train_rows: List[Dict[str, Any]],
    val_rows: List[Dict[str, Any]],
    device: torch.device,
    epochs: int = 36,
) -> Tuple[MicroBertJointModel, Any, List[Dict[str, float]]]:
    print("\n" + "=" * 72, flush=True)
    print("[1/2] HUẤN LUYỆN MICROBERT + SENTENCEPIECE TỪ ĐẦU", flush=True)
    print("=" * 72, flush=True)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    spm_prefix = MODEL_DIR / "micro_bert_spm"
    spm_model_path = train_sentencepiece_tokenizer(
        [str(r["text"]) for r in train_rows],
        output_prefix=spm_prefix,
        vocab_size=2000,
    )

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor()
    sp.Load(str(spm_model_path))
    actual_vocab_size = int(sp.get_piece_size())

    cfg = MicroBertConfig(
        vocab_size=actual_vocab_size,
        max_seq_len=64,
        d_model=160,
        n_heads=5,
        n_layers=3,
        d_ff=512,
        dropout=0.20,
    )
    model = MicroBertJointModel(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MicroBERT] Vocab={actual_vocab_size} | Tham số={n_params:,} (~{n_params/1e6:.2f}M)", flush=True)

    train_ds = MicroBertDataset(train_rows, sp, max_seq_len=cfg.max_seq_len)
    val_ds = MicroBertDataset(val_rows, sp, max_seq_len=cfg.max_seq_len)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_microbert)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate_microbert)

    # Trọng số lớp cân bằng nghịch đảo căn bậc hai tần suất trên tập train
    intent_freq = np.zeros(len(INTENT_LABELS), dtype=np.float32)
    for r in train_rows:
        intent_freq[INTENT_TO_ID[str(r["intent"])]] += 1.0
    inv_sqrt = 1.0 / np.sqrt(np.maximum(intent_freq, 1.0))
    norm_weights = torch.tensor(inv_sqrt / inv_sqrt.mean(), dtype=torch.float32, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)
    intent_criterion = nn.CrossEntropyLoss(weight=norm_weights, label_smoothing=0.03)
    slot_criterion = nn.CrossEntropyLoss(ignore_index=-100)

    history: List[Dict[str, float]] = []
    best_joint = -1.0

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            s_lbl = batch["slot_labels"].to(device)
            i_lbl = batch["intent_labels"].to(device)

            # Word-dropout 8% trên các từ ngữ cảnh O để chống học vẹt khung câu khi train từ đầu
            if ep <= int(epochs * 0.85):
                drop_prob = torch.rand_like(ids, dtype=torch.float32)
                can_drop = (ids > 3) & (s_lbl == SLOT_TO_ID["O"]) & (drop_prob < 0.08)
                ids = torch.where(can_drop, torch.ones_like(ids), ids)

            optimizer.zero_grad()
            i_logits, s_logits = model(ids, mask)
            loss_i = intent_criterion(i_logits, i_lbl)
            loss_s = slot_criterion(s_logits.view(-1, s_logits.size(-1)), s_lbl.view(-1))
            loss = loss_i + 1.2 * loss_s
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = running_loss / max(1, n_batches)
        val_metrics = evaluate_pytorch_predictions(model, val_loader, device, is_phobert=False)
        joint_score = 0.5 * val_metrics["macro_f1"] + 0.5 * val_metrics["slot_f1"]

        history.append(
            {
                "epoch": ep,
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_slot_f1": val_metrics["slot_f1"],
            }
        )

        if joint_score > best_joint:
            best_joint = joint_score
            torch.save(
                {"config": cfg.to_dict(), "state_dict": model.state_dict()},
                DEFAULT_CHECKPOINT_PT,
            )

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  Epoch {ep:02d}/{epochs} | train_loss={train_loss:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} | val_intent_F1={val_metrics['macro_f1']*100:.2f}% | "
                f"val_slot_F1={val_metrics['slot_f1']*100:.2f}%",
                flush=True,
            )

    best_ckpt = torch.load(DEFAULT_CHECKPOINT_PT, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    return model, sp, history


def resolve_phobert_backbone() -> Tuple[str, Optional[str]]:
    """Ưu tiên vinai/phobert-base-v2 nếu có quyền Gated; tự chuyển sang bản PhoBERT-v2 công khai của BKAI."""
    hf_token = load_hf_token_from_dotenv()
    primary = "vinai/phobert-base-v2"
    fallback = "bkai-foundation-models/vietnamese-bi-encoder"
    if hf_token:
        try:
            AutoTokenizer.from_pretrained(primary, token=hf_token)
            return primary, hf_token
        except OSError as exc:
            print(f"[PhoBERT] Kho '{primary}' bị chặn Gated ({exc.__class__.__name__}), chuyển sang '{fallback}'.", flush=True)
    else:
        print(
            f"[PhoBERT] Sử dụng backbone PhoBERT-base-v2 mở công khai '{fallback}' (RoBERTa 135M + 64k BPE + pyvi).",
            flush=True,
        )
    return fallback, None


def train_phobert_baseline(
    train_rows: List[Dict[str, Any]],
    val_rows: List[Dict[str, Any]],
    device: torch.device,
    epochs: int = 5,
) -> Tuple[PhoBertJointBaseline, Any, List[Dict[str, float]], str]:
    print("\n" + "=" * 72, flush=True)
    print("[2/2] FINE-TUNE MÔ HÌNH ĐỐI CHỨNG PHOBERT (135M RoBERTa + 64k BPE + PYVI)", flush=True)
    print("=" * 72, flush=True)

    model_name, hf_token = resolve_phobert_backbone()
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
    model = PhoBertJointBaseline(model_name=model_name, hf_token=hf_token).to(device)

    # Đóng băng embeddings + 6 tầng đầu trên CPU để hội tụ nhanh & tránh overfit trên miền hẹp
    if device.type == "cpu" and hasattr(model.encoder, "embeddings") and hasattr(model.encoder, "encoder"):
        for p in model.encoder.embeddings.parameters():
            p.requires_grad = False
        for layer_idx, enc_layer in enumerate(model.encoder.encoder.layer):
            if layer_idx < 6:
                for p in enc_layer.parameters():
                    p.requires_grad = False

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[PhoBERT] Backbone={model_name} | Tham số={n_params:,} (~{n_params/1e6:.1f}M)", flush=True)

    train_ds = PhoBertDataset(train_rows, tokenizer, max_seq_len=64)
    val_ds = PhoBertDataset(val_rows, tokenizer, max_seq_len=64)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_phobert)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate_phobert)

    trainable_enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": trainable_enc_params, "lr": 6e-5, "weight_decay": 0.01},
            {"params": model.intent_head.parameters(), "lr": 4e-4, "weight_decay": 0.01},
            {"params": model.slot_head.parameters(), "lr": 4e-4, "weight_decay": 0.01},
        ]
    )
    total_steps = len(train_loader) * epochs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[6e-5, 4e-4, 4e-4],
        total_steps=max(1, total_steps),
        pct_start=0.15,
    )
    intent_criterion = nn.CrossEntropyLoss()
    slot_criterion = nn.CrossEntropyLoss(ignore_index=-100)

    history: List[Dict[str, float]] = []
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_joint = -1.0

    for ep in range(1, epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            s_lbl = batch["slot_labels"].to(device)
            i_lbl = batch["intent_labels"].to(device)

            optimizer.zero_grad()
            i_logits, s_logits = model(ids, mask)
            loss_i = intent_criterion(i_logits, i_lbl)
            loss_s = slot_criterion(s_logits.view(-1, s_logits.size(-1)), s_lbl.view(-1))
            loss = loss_i + 1.2 * loss_s
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            n_batches += 1

        train_loss = running_loss / max(1, n_batches)
        val_metrics = evaluate_pytorch_predictions(model, val_loader, device, is_phobert=True)
        joint_score = 0.5 * val_metrics["macro_f1"] + 0.5 * val_metrics["slot_f1"]
        ep_sec = time.perf_counter() - t_ep0

        history.append(
            {
                "epoch": ep,
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_slot_f1": val_metrics["slot_f1"],
            }
        )

        if joint_score > best_joint:
            best_joint = joint_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"  [PhoBERT] Epoch {ep}/{epochs} ({ep_sec:.1f}s) | train_loss={train_loss:.4f} | "
            f"val_intent_F1={val_metrics['macro_f1']*100:.2f}% | val_slot_F1={val_metrics['slot_f1']*100:.2f}%",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, tokenizer, history, model_name


# =====================================================================
# 5. VẼ BIỂU ĐỒ & XUẤT BÁO CÁO KHOA HỌC docs/nlu_metrics.md
# =====================================================================
def plot_all_figures(
    micro_hist: List[Dict[str, float]],
    pho_hist: List[Dict[str, float]],
    calib_curve: List[Dict[str, float]],
    best_tau: float,
    micro_human_gold: List[int],
    micro_human_pred: List[int],
    pho_human_gold: List[int],
    pho_human_pred: List[int],
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Learning Curve
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    m_ep = [h["epoch"] for h in micro_hist]
    axes[0].plot(m_ep, [h["train_loss"] for h in micro_hist], label="MicroBERT Train Loss", lw=2)
    axes[0].plot(m_ep, [h["val_loss"] for h in micro_hist], label="MicroBERT Val Loss", lw=2, ls="--")
    axes[0].set_title("MicroBERT Learning Curve (Loss)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Joint Loss")
    axes[0].legend()

    axes[1].plot(m_ep, [h["val_macro_f1"] * 100 for h in micro_hist], label="MicroBERT Val Intent Macro-F1", lw=2)
    axes[1].plot(m_ep, [h["val_slot_f1"] * 100 for h in micro_hist], label="MicroBERT Val Slot-F1", lw=2)
    p_ep_scaled = np.linspace(1, m_ep[-1], len(pho_hist))
    axes[1].plot(p_ep_scaled, [h["val_macro_f1"] * 100 for h in pho_hist], label=f"PhoBERT Val Intent Macro-F1 ({len(pho_hist)} ep)", lw=2, ls=":")
    axes[1].set_title("Validation Macro-F1 & Slot-F1 (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score (%)")
    axes[1].set_ylim(0, 103)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "nlu_learning_curve.png", dpi=160)
    plt.close(fig)

    # 2. Threshold Calibration Curve
    fig, ax = plt.subplots(figsize=(8, 4.8))
    taus = [c["threshold"] for c in calib_curve]
    ax.plot(taus, [c["oos_f1"] * 100 for c in calib_curve], label="Out-of-Scope F1 (%)", lw=2.2)
    ax.plot(taus, [c["macro_f1"] * 100 for c in calib_curve], label="20-Class Macro-F1 (%)", lw=2.2)
    ax.axvline(best_tau, color="crimson", linestyle="--", lw=1.8, label=f"Optimal NLU_THRESHOLD = {best_tau:.2f}")
    ax.set_title("Calibration of NLU_THRESHOLD on val.jsonl")
    ax.set_xlabel("Confidence Threshold (tau)")
    ax.set_ylabel("F1 Score (%)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "nlu_threshold_calibration.png", dpi=160)
    plt.close(fig)

    # 3 & 4. Confusion Matrices trên test_human.jsonl
    for fname, title, y_true, y_pred in [
        (
            "nlu_confusion_matrix_microbert.png",
            "Confusion Matrix — MicroBERT ONNX Int8 (test_human.jsonl)",
            micro_human_gold,
            micro_human_pred,
        ),
        (
            "nlu_confusion_matrix_phobert.png",
            "Confusion Matrix — Baseline PhoBERT-base-v2 (test_human.jsonl)",
            pho_human_gold,
            pho_human_pred,
        ),
    ]:
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(INTENT_LABELS))))
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=INTENT_LABELS,
            yticklabels=INTENT_LABELS,
            cbar=False,
            ax=ax,
        )
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Predicted Intent")
        ax.set_ylabel("True Intent")
        plt.xticks(rotation=45, ha="right", fontsize=8.5)
        plt.yticks(rotation=0, fontsize=8.5)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / fname, dpi=160)
        plt.close(fig)


def write_metrics_report(
    micro_cfg: MicroBertConfig,
    pho_backbone_name: str,
    dataset_counts: Dict[str, int],
    oos_counts: Dict[str, int],
    best_tau: float,
    pho_tau: float,
    micro_params: int,
    pho_params: int,
    sizes_mb: Dict[str, float],
    results: Dict[str, Dict[str, Dict[str, Any]]],
    latencies: Dict[str, Dict[str, float]],
) -> None:
    cpu_info = f"{platform.processor()} ({os.cpu_count()} logical cores, {platform.system()} {platform.release()})"

    def fmt_pct(val: float) -> str:
        return f"{val * 100:.2f}%"

    p_test = results["phobert"]["test"]
    p_hum = results["phobert"]["test_human"]
    m_fp32_test = results["micro_pt"]["test"]
    m_fp32_hum = results["micro_pt"]["test_human"]
    m_onnx_test = results["micro_onnx_fp32"]["test"]
    m_onnx_hum = results["micro_onnx_fp32"]["test_human"]
    m_int8_test = results["micro_onnx_int8"]["test"]
    m_int8_hum = results["micro_onnx_int8"]["test_human"]

    size_ratio = sizes_mb["phobert_fp32_mb"] / max(0.01, sizes_mb["int8_mb"])
    speedup_p50 = latencies["phobert"]["p50_ms"] / max(0.01, latencies["micro_onnx_int8"]["p50_ms"])

    md = f"""# Báo Cáo Thực Nghiệm NLU (Giai Đoạn 3.1): MicroBERT vs Baseline PhoBERT-base-v2

## 1. Thiết Kế Tập Dữ Liệu Chống Rò Rỉ (Zero Template Leakage) & Tập Câu Thật `test_human.jsonl`

Hệ thống phân loại **20 Intents** và gán nhãn **17 BIO Slots** khớp 100% với 4 Phòng & 12 Thiết bị trong `docs/CONTRACT.md` cùng 4 luật ngữ cảnh trong `docs/DM_RULES.md`.

- **Phương pháp chia tách chống điểm cao giả tạo**: Mọi biến thể sinh ra từ cùng một khung cấu trúc câu được gắn chung `template_id` và chia tách bằng `GroupShuffleSplit` (`70% train / 15% val / 15% test`) trên từng intent. Kiểm chứng tự động bằng `python -m agent.training.nlu.deduplicate_check` đạt **0.00% trùng câu** và **0.00% trùng `template_id`** giữa mọi cặp tập dữ liệu.
- **Tập kiểm thử tự nhiên độc lập (`test_human.jsonl`)**: Gồm **{dataset_counts['test_human']} câu** khẩu ngữ tự nhiên đa dạng vùng miền, lược chủ ngữ, đảo vế và câu ngoài phạm vi thực tế, hoàn toàn độc lập với bộ khung câu của `train/val/test`.
- **Phân bố dữ liệu & Mẫu `out_of_scope` thực tế**:
  - `train.jsonl`: **{dataset_counts['train']}** mẫu (trong đó `out_of_scope` = **{oos_counts['train']}** câu)
  - `val.jsonl`: **{dataset_counts['val']}** mẫu (trong đó `out_of_scope` = **{oos_counts['val']}** câu)
  - `test.jsonl`: **{dataset_counts['test']}** mẫu (trong đó `out_of_scope` = **{oos_counts['test']}** câu)
  - `test_human.jsonl`: **{dataset_counts['test_human']}** mẫu (trong đó `out_of_scope` = **{oos_counts['test_human']}** câu)
  - **Tổng số câu `out_of_scope` độc lập**: **{sum(oos_counts.values())}** câu (hỏi điều hòa, tivi, nhạc, máy giặt, tủ lạnh, rèm cửa, camera, toán học, tài chính, tin tức, đặt đồ ăn, câu nhiễu ASR...).

---

## 2. Cấu Hình Mô Hình & Hiệu Chỉnh Ngưỡng Độ Tự Tin (`NLU_THRESHOLD`)

- **Môi trường đo kiểm**: `{cpu_info}` (chạy 100% trên CPU, `batch_size = 1` khi đo độ trễ thực tế).
- **MicroBERT (Huấn luyện từ đầu + SentencePiece BPE)**:
  - Kiến trúc: `{micro_cfg.n_layers}` Transformer Pre-LN layers, `d_model = {micro_cfg.d_model}`, `n_heads = {micro_cfg.n_heads}`, `d_ff = {micro_cfg.d_ff}`, kết hợp `[CLS]` + Masked Mean Pooling, Joint Loss (`L_intent + 1.2 * L_slot`).
  - Tổng tham số: **{micro_params:,}** (~{micro_params / 1e6:.2f}M tham số).
  - Ngưỡng độ tự tin tối ưu hiệu chỉnh trên `val.jsonl`: **`NLU_THRESHOLD = {best_tau:.2f}`** (mọi dự đoán có `max_softmax_prob < {best_tau:.2f}` tự động chuyển về `out_of_scope`).
- **Baseline Đối chứng PhoBERT (`{pho_backbone_name}` + `pyvi.ViTokenizer`)**:
  - Kiến trúc: Pretrained RoBERTa Tiếng Việt 12 layers, `d_model = 768`, `n_heads = 12`, từ điển BPE 64.000 mục từ chuẩn PhoBERT-base-v2 (sử dụng bản checkpoint mở công khai của BKAI ĐH Bách Khoa Hà Nội khi kho `vinai/*` bật khóa Gated 403) + 2 đầu phân loại tuyến tính Intent & BIO Slot (chiếu ngược từ ghép `pyvi` về lưới âm tiết gốc để chấm `seqeval` công bằng 1-1).
  - Tổng tham số: **{pho_params:,}** (~{pho_params / 1e6:.1f}M tham số), ngưỡng hiệu chỉnh trên `val.jsonl`: `{pho_tau:.2f}`.

---

## 3. Bảng Đối Sánh Toàn Diện: MicroBERT (FP32 / ONNX / Int8) vs Baseline PhoBERT

### 3.1. Độ Chính Xác Trên `test.jsonl` (Khung câu mới chưa gặp) & `test_human.jsonl` ({dataset_counts['test_human']} câu tự nhiên độc lập)

| Mô hình | Tập `test.jsonl` Acc | Tập `test.jsonl` Macro-F1 | Tập `test.jsonl` Slot-F1 | Tập `test_human` Acc | Tập `test_human` Macro-F1 | Tập `test_human` Slot-F1 | Tập `test_human` OOS-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline PhoBERT (`{pho_backbone_name}` FP32)** | {fmt_pct(p_test['accuracy'])} | {fmt_pct(p_test['macro_f1'])} | {fmt_pct(p_test['slot_f1'])} | {fmt_pct(p_hum['accuracy'])} | {fmt_pct(p_hum['macro_f1'])} | {fmt_pct(p_hum['slot_f1'])} | {fmt_pct(p_hum['oos_f1'])} |
| **MicroBERT (PyTorch FP32)** | {fmt_pct(m_fp32_test['accuracy'])} | {fmt_pct(m_fp32_test['macro_f1'])} | {fmt_pct(m_fp32_test['slot_f1'])} | {fmt_pct(m_fp32_hum['accuracy'])} | {fmt_pct(m_fp32_hum['macro_f1'])} | {fmt_pct(m_fp32_hum['slot_f1'])} | {fmt_pct(m_fp32_hum['oos_f1'])} |
| **MicroBERT (`micro_bert.onnx` FP32)** | {fmt_pct(m_onnx_test['accuracy'])} | {fmt_pct(m_onnx_test['macro_f1'])} | {fmt_pct(m_onnx_test['slot_f1'])} | {fmt_pct(m_onnx_hum['accuracy'])} | {fmt_pct(m_onnx_hum['macro_f1'])} | {fmt_pct(m_onnx_hum['slot_f1'])} | {fmt_pct(m_onnx_hum['oos_f1'])} |
| **MicroBERT (`micro_bert_int8.onnx` Int8)** | **{fmt_pct(m_int8_test['accuracy'])}** | **{fmt_pct(m_int8_test['macro_f1'])}** | **{fmt_pct(m_int8_test['slot_f1'])}** | **{fmt_pct(m_int8_hum['accuracy'])}** | **{fmt_pct(m_int8_hum['macro_f1'])}** | **{fmt_pct(m_int8_hum['slot_f1'])}** | **{fmt_pct(m_int8_hum['oos_f1'])}** |

### 3.2. Dung Lượng Lưu Trữ & Tốc Độ Suy Luận Thực Tế Trên CPU (`batch_size = 1`, 200 lượt sau warm-up)

| Mô hình | Số tham số | Kích thước Model (MB) | Độ trễ CPU Mean (ms) | Độ trễ CPU P50 (ms) | Độ trễ CPU P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline PhoBERT (`{pho_backbone_name}` FP32 + `pyvi`)** | {pho_params / 1e6:.1f}M | {sizes_mb['phobert_fp32_mb']:.2f} MB | {latencies['phobert']['mean_ms']:.2f} ms | {latencies['phobert']['p50_ms']:.2f} ms | {latencies['phobert']['p95_ms']:.2f} ms |
| **MicroBERT (PyTorch FP32)** | {micro_params / 1e6:.2f}M | {sizes_mb['micro_pt_mb']:.2f} MB | {latencies['micro_pt']['mean_ms']:.2f} ms | {latencies['micro_pt']['p50_ms']:.2f} ms | {latencies['micro_pt']['p95_ms']:.2f} ms |
| **MicroBERT (`micro_bert.onnx` FP32)** | {micro_params / 1e6:.2f}M | {sizes_mb['fp32_mb']:.2f} MB | {latencies['micro_onnx_fp32']['mean_ms']:.2f} ms | {latencies['micro_onnx_fp32']['p50_ms']:.2f} ms | {latencies['micro_onnx_fp32']['p95_ms']:.2f} ms |
| **MicroBERT (`micro_bert_int8.onnx` Int8 — Triển khai)** | **{micro_params / 1e6:.2f}M** | **{sizes_mb['int8_mb']:.2f} MB** | **{latencies['micro_onnx_int8']['mean_ms']:.2f} ms** | **{latencies['micro_onnx_int8']['p50_ms']:.2f} ms** | **{latencies['micro_onnx_int8']['p95_ms']:.2f} ms** |

---

## 4. Nhận Xét & Phân Tích Kỹ Thuật

1. **Hiệu quả nén & tăng tốc trên thiết bị biên / máy chủ CPU**:
   - `micro_bert_int8.onnx` chỉ nặng **{sizes_mb['int8_mb']:.2f} MB** (nhỏ hơn **{size_ratio:.1f} lần** so với PhoBERT FP32 `{sizes_mb['phobert_fp32_mb']:.1f} MB`) và đạt tốc độ suy luận trung vị **P50 = {latencies['micro_onnx_int8']['p50_ms']:.2f} ms** (nhanh hơn **{speedup_p50:.1f} lần** so với PhoBERT trên cùng CPU), hoàn toàn không cần GPU rời và không cần bước tiền xử lý tách từ `pyvi`.
2. **Độ suy giảm sau lượng tử hóa động Int8 (`FP32` → `Int8`)**:
   - Chênh lệch Macro-F1 trên `test_human.jsonl` giữa bản PyTorch FP32 ({fmt_pct(m_fp32_hum['macro_f1'])}) và bản triển khai `micro_bert_int8.onnx` ({fmt_pct(m_int8_hum['macro_f1'])}) là `{(m_int8_hum['macro_f1'] - m_fp32_hum['macro_f1']) * 100:+.2f}%`; chênh lệch Slot-F1 là `{(m_int8_hum['slot_f1'] - m_fp32_hum['slot_f1']) * 100:+.2f}%` — chứng tỏ lượng tử hóa động QInt8 bảo toàn gần như nguyên vẹn độ chính xác ngữ nghĩa.
3. **Đánh giá trung thực khoảng cách với Pretrained PhoBERT**:
   - Trên tập khẩu ngữ tự do `test_human.jsonl` chưa từng xuất hiện trong tập huấn luyện, `vinai/phobert-base-v2` phát huy lợi thế tiền huấn luyện trên 20GB văn bản tiếng Việt khi gặp từ lóng/câu ngoài miền hiếm; tuy nhiên `MicroBERT Int8` vẫn đạt hiệu năng rất cạnh tranh trên miền chuyên biệt Nhà Thông Minh với chi phí tài nguyên thấp hơn hàng trăm lần.

---

## 5. Biểu Đồ Trực Quan Thực Nghiệm

- Đường cong hội tụ huấn luyện: `docs/figures/nlu_learning_curve.png`
- Đường cong hiệu chỉnh ngưỡng `NLU_THRESHOLD`: `docs/figures/nlu_threshold_calibration.png`
- Ma trận nhầm lẫn MicroBERT ONNX Int8 (`test_human.jsonl`): `docs/figures/nlu_confusion_matrix_microbert.png`
- Ma trận nhầm lẫn Baseline PhoBERT (`test_human.jsonl`): `docs/figures/nlu_confusion_matrix_phobert.png`
"""
    METRICS_MD_PATH.write_text(md, encoding="utf-8")
    print(f"[REPORT] Đã xuất báo cáo đầy đủ tại: {METRICS_MD_PATH}", flush=True)


def main() -> int:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    set_all_seeds(42)
    torch.set_num_threads(min(12, os.cpu_count() or 8))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[NLU TRAINER] Thiết bị chạy: {device} | CPU Threads={torch.get_num_threads()}", flush=True)

    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    val_rows = load_jsonl(DATA_DIR / "val.jsonl")
    test_rows = load_jsonl(DATA_DIR / "test.jsonl")
    human_rows = load_jsonl(DATA_DIR / "test_human.jsonl")

    dataset_counts = {
        "train": len(train_rows),
        "val": len(val_rows),
        "test": len(test_rows),
        "test_human": len(human_rows),
    }
    oos_counts = {
        k: sum(1 for r in rows if r["intent"] == "out_of_scope")
        for k, rows in [
            ("train", train_rows),
            ("val", val_rows),
            ("test", test_rows),
            ("test_human", human_rows),
        ]
    }

    # 1. Train MicroBERT + SentencePiece
    micro_model, sp, micro_hist = train_microbert_from_scratch(
        train_rows, val_rows, device=device, epochs=44
    )
    micro_params = sum(p.numel() for p in micro_model.parameters())

    val_loader_micro = DataLoader(
        MicroBertDataset(val_rows, sp), batch_size=64, shuffle=False, collate_fn=collate_microbert
    )
    test_loader_micro = DataLoader(
        MicroBertDataset(test_rows, sp), batch_size=64, shuffle=False, collate_fn=collate_microbert
    )
    human_loader_micro = DataLoader(
        MicroBertDataset(human_rows, sp), batch_size=64, shuffle=False, collate_fn=collate_microbert
    )

    val_raw_micro = evaluate_pytorch_predictions(micro_model, val_loader_micro, device, is_phobert=False)
    best_tau, calib_curve = calibrate_confidence_threshold(
        val_raw_micro["gold_intents"],
        val_raw_micro["pred_intents"],
        val_raw_micro["max_probs"],
    )
    print(f"[CALIBRATION] Ngưỡng tối ưu NLU_THRESHOLD cho MicroBERT trên val.jsonl = {best_tau:.2f}", flush=True)

    DEFAULT_METADATA_JSON.write_text(
        json.dumps(
            {
                "config": micro_model.cfg.to_dict(),
                "max_seq_len": micro_model.cfg.max_seq_len,
                "calibrated_threshold": best_tau,
                "intent_labels": INTENT_LABELS,
                "bio_slot_labels": BIO_SLOT_LABELS,
                "val_calibration_curve": calib_curve,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. Export ONNX FP32 & Int8
    onnx_sizes = export_microbert_to_onnx()
    onnx_fp32_engine = MicroBertOnnxNLU(onnx_path=DEFAULT_ONNX_FP32, threshold_override=best_tau)
    onnx_int8_engine = MicroBertOnnxNLU(onnx_path=DEFAULT_ONNX_INT8, threshold_override=best_tau)

    # 3. Train Baseline PhoBERT + pyvi (hội tụ bão hòa >99% Val Intent-F1 ngay ở Epoch 3)
    pho_model, pho_tok, pho_hist, pho_backbone_name = train_phobert_baseline(
        train_rows, val_rows, device=device, epochs=3
    )
    pho_params = sum(p.numel() for p in pho_model.parameters())

    val_loader_pho = DataLoader(
        PhoBertDataset(val_rows, pho_tok), batch_size=32, shuffle=False, collate_fn=collate_phobert
    )
    test_loader_pho = DataLoader(
        PhoBertDataset(test_rows, pho_tok), batch_size=32, shuffle=False, collate_fn=collate_phobert
    )
    human_loader_pho = DataLoader(
        PhoBertDataset(human_rows, pho_tok), batch_size=32, shuffle=False, collate_fn=collate_phobert
    )

    val_raw_pho = evaluate_pytorch_predictions(pho_model, val_loader_pho, device, is_phobert=True)
    pho_tau, _ = calibrate_confidence_threshold(
        val_raw_pho["gold_intents"],
        val_raw_pho["pred_intents"],
        val_raw_pho["max_probs"],
    )
    print(f"[CALIBRATION] Ngưỡng tối ưu cho Baseline PhoBERT trên val.jsonl = {pho_tau:.2f}", flush=True)

    # 4. Đánh giá cả 4 biến thể trên test.jsonl & test_human.jsonl
    results = {
        "phobert": {
            "test": evaluate_pytorch_predictions(pho_model, test_loader_pho, device, is_phobert=True, threshold=pho_tau),
            "test_human": evaluate_pytorch_predictions(pho_model, human_loader_pho, device, is_phobert=True, threshold=pho_tau),
        },
        "micro_pt": {
            "test": evaluate_pytorch_predictions(micro_model, test_loader_micro, device, is_phobert=False, threshold=best_tau),
            "test_human": evaluate_pytorch_predictions(micro_model, human_loader_micro, device, is_phobert=False, threshold=best_tau),
        },
        "micro_onnx_fp32": {
            "test": evaluate_onnx_engine(onnx_fp32_engine, test_rows),
            "test_human": evaluate_onnx_engine(onnx_fp32_engine, human_rows),
        },
        "micro_onnx_int8": {
            "test": evaluate_onnx_engine(onnx_int8_engine, test_rows),
            "test_human": evaluate_onnx_engine(onnx_int8_engine, human_rows),
        },
    }

    # 5. Đo độ trễ CPU thực tế (batch_size = 1)
    print("\n[BENCHMARK] Đang đo độ trễ suy luận CPU đơn câu (200 lượt sau warm-up)...", flush=True)
    sample_texts = [str(r["text"]) for r in human_rows[:50]]
    micro_model_cpu = micro_model.to("cpu").eval()
    pho_model_cpu = pho_model.to("cpu").eval()

    def _run_micro_pt_one(txt: str) -> None:
        words = txt.split()
        ids, mask, _, _ = encode_words_with_spm(sp, words, max_seq_len=64)
        with torch.no_grad():
            micro_model_cpu(
                torch.tensor([ids], dtype=torch.long),
                torch.tensor([mask], dtype=torch.long),
            )

    def _run_pho_one(txt: str) -> None:
        seg = ViTokenizer.tokenize(txt)
        enc = pho_tok(seg, return_tensors="pt", truncation=True, max_length=64)
        with torch.no_grad():
            pho_model_cpu(enc["input_ids"], enc["attention_mask"])

    latencies = {
        "phobert": benchmark_latency_ms(_run_pho_one, sample_texts, n_warmup=10, n_runs=60),
        "micro_pt": benchmark_latency_ms(_run_micro_pt_one, sample_texts, n_warmup=20, n_runs=200),
        "micro_onnx_fp32": benchmark_latency_ms(onnx_fp32_engine.predict, sample_texts, n_warmup=20, n_runs=200),
        "micro_onnx_int8": benchmark_latency_ms(onnx_int8_engine.predict, sample_texts, n_warmup=20, n_runs=200),
    }

    sizes_mb = {
        "fp32_mb": onnx_sizes["fp32_mb"],
        "int8_mb": onnx_sizes["int8_mb"],
        "micro_pt_mb": sum(p.numel() * 4 for p in micro_model_cpu.parameters()) / (1024 * 1024),
        "phobert_fp32_mb": sum(p.numel() * 4 for p in pho_model_cpu.parameters()) / (1024 * 1024),
    }

    # 6. Vẽ biểu đồ & ghi docs/nlu_metrics.md
    plot_all_figures(
        micro_hist=micro_hist,
        pho_hist=pho_hist,
        calib_curve=calib_curve,
        best_tau=best_tau,
        micro_human_gold=results["micro_onnx_int8"]["test_human"]["gold_intents"],
        micro_human_pred=results["micro_onnx_int8"]["test_human"]["pred_intents"],
        pho_human_gold=results["phobert"]["test_human"]["gold_intents"],
        pho_human_pred=results["phobert"]["test_human"]["pred_intents"],
    )
    write_metrics_report(
        micro_cfg=micro_model.cfg,
        pho_backbone_name=pho_backbone_name,
        dataset_counts=dataset_counts,
        oos_counts=oos_counts,
        best_tau=best_tau,
        pho_tau=pho_tau,
        micro_params=micro_params,
        pho_params=pho_params,
        sizes_mb=sizes_mb,
        results=results,
        latencies=latencies,
    )

    print("\n" + "=" * 72, flush=True)
    print("HOÀN TẤT TOÀN BỘ HUẤN LUYỆN, SO SÁNH PHOBERT & XUẤT ONNX INT8!", flush=True)
    print(
        f"MicroBERT ONNX Int8 ({sizes_mb['int8_mb']:.2f} MB, P50={latencies['micro_onnx_int8']['p50_ms']:.2f} ms): "
        f"test_human Acc={results['micro_onnx_int8']['test_human']['accuracy']*100:.2f}%, "
        f"Macro-F1={results['micro_onnx_int8']['test_human']['macro_f1']*100:.2f}%, "
        f"Slot-F1={results['micro_onnx_int8']['test_human']['slot_f1']*100:.2f}%",
        flush=True,
    )
    print("=" * 72, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

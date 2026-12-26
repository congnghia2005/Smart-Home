"""Kiến trúc MicroBERT Joint Intent & Slot Tagging huấn luyện từ đầu + SentencePiece Tokenizer.

QUY TẮC BẤT KHẢ XÂM PHẠM:
- Thuộc package agent/ -> TUYỆT ĐỐI KHÔNG import bất kỳ module nào từ backend/.
- Thiết kế bằng các phép toán Tensor chuẩn (Linear, LayerNorm, MatMul, Softmax, GELU) để xuất sang
  ONNX Opset 17 và lượng tử hóa động Int8 (quantize_dynamic) sạch 100% không lỗi nested-tensor.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import sentencepiece as spm
import torch
from torch import nn
import torch.nn.functional as F

from agent.nlu_labels import BIO_SLOT_LABELS, INTENT_LABELS

PAD_ID = 0
UNK_ID = 1
CLS_ID = 2
SEP_ID = 3


@dataclass
class MicroBertConfig:
    vocab_size: int = 2000
    max_seq_len: int = 64
    d_model: int = 160
    n_heads: int = 5
    n_layers: int = 3
    d_ff: int = 512
    dropout: float = 0.20
    num_intents: int = len(INTENT_LABELS)
    num_slots: int = len(BIO_SLOT_LABELS)

    def to_dict(self) -> Dict[str, int | float]:
        return asdict(self)


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention tường minh tương thích hoàn hảo với ONNX Export & Int8 Quantization."""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model phải chia hết cho n_heads.")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.size()
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        # attention_mask: [bsz, seq_len] (1 cho token thật, 0 cho PAD)
        mask_4d = (1.0 - attention_mask.to(x.dtype)).unsqueeze(1).unsqueeze(2) * -1e4
        scores = scores + mask_4d

        probs = torch.softmax(scores, dim=-1)
        probs = self.attn_drop(probs)

        context = torch.matmul(probs, v)
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(context)


class MicroBertEncoderLayer(nn.Module):
    """Khối Pre-LayerNorm Transformer Encoder ổn định hội tụ khi huấn luyện từ đầu."""

    def __init__(self, cfg: MicroBertConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadSelfAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.drop1 = nn.Dropout(cfg.dropout)

        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ffn_in = nn.Linear(cfg.d_model, cfg.d_ff)
        self.ffn_out = nn.Linear(cfg.d_ff, cfg.d_model)
        self.drop2 = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop1(self.attn(h, attention_mask))

        h2 = self.norm2(x)
        ffn_out = self.ffn_out(self.drop2(F.gelu(self.ffn_in(h2))))
        x = x + self.drop2(ffn_out)
        return x


class MicroBertJointModel(nn.Module):
    """Mô hình MicroBERT kết hợp phân loại 20 Intents và gán nhãn 17 BIO Slots trong 1 lượt chạy."""

    def __init__(self, cfg: MicroBertConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=PAD_ID)
        self.position_embeddings = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.emb_norm = nn.LayerNorm(cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)

        self.layers = nn.ModuleList([MicroBertEncoderLayer(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model)

        # Kết hợp vector [CLS] và Masked Mean Pooling để tăng độ nhạy ngữ nghĩa câu ngắn + OOS
        self.intent_pooler = nn.Linear(cfg.d_model * 2, cfg.d_model)
        self.intent_drop = nn.Dropout(cfg.dropout)
        self.intent_classifier = nn.Linear(cfg.d_model, cfg.num_intents)

        self.slot_drop = nn.Dropout(cfg.dropout)
        self.slot_classifier = nn.Linear(cfg.d_model, cfg.num_slots)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].fill_(0.0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len = input_ids.size()
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)

        x = self.word_embeddings(input_ids) + self.position_embeddings(positions)
        x = self.emb_drop(self.emb_norm(x))

        for layer in self.layers:
            x = layer(x, attention_mask)

        seq_out = self.final_norm(x)

        cls_vec = seq_out[:, 0, :]
        mask_f = attention_mask.to(seq_out.dtype).unsqueeze(-1)
        denom = torch.clamp(mask_f.sum(dim=1), min=1.0)
        mean_vec = (seq_out * mask_f).sum(dim=1) / denom

        pooled = torch.tanh(self.intent_pooler(torch.cat([cls_vec, mean_vec], dim=-1)))
        intent_logits = self.intent_classifier(self.intent_drop(pooled))
        slot_logits = self.slot_classifier(self.slot_drop(seq_out))
        return intent_logits, slot_logits


def train_sentencepiece_tokenizer(
    train_texts: List[str],
    output_prefix: Path,
    vocab_size: int = 2000,
) -> Path:
    """Huấn luyện SentencePiece BPE từ đầu CHỈ trên tập train.jsonl (giữ trọn âm tiết & hình vị Tiếng Việt)."""
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    corpus_tmp = output_prefix.parent / "_spm_train_corpus.txt"
    corpus_tmp.write_text(
        "\n".join(t.lower().strip() for t in train_texts if t.strip()) + "\n",
        encoding="utf-8",
    )
    try:
        spm.SentencePieceTrainer.Train(
            input=str(corpus_tmp),
            model_prefix=str(output_prefix),
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            pad_id=PAD_ID,
            unk_id=UNK_ID,
            bos_id=CLS_ID,
            eos_id=SEP_ID,
            pad_piece="[PAD]",
            unk_piece="[UNK]",
            bos_piece="[CLS]",
            eos_piece="[SEP]",
            hard_vocab_limit=False,
        )
    finally:
        if corpus_tmp.exists():
            corpus_tmp.unlink()
    return output_prefix.with_suffix(".model")


def encode_words_with_spm(
    sp: spm.SentencePieceProcessor,
    words: List[str],
    max_seq_len: int = 64,
    word_slot_ids: Optional[List[int]] = None,
) -> Tuple[List[int], List[int], List[int], List[int]]:
    """Mã hóa danh sách từ thành subwords kèm ánh xạ vị trí subword đầu tiên của từng từ.

    Trả về:
        input_ids, attention_mask, aligned_slot_labels (-100 ở subword phụ/CLS/SEP), word_first_positions
    """
    input_ids: List[int] = [CLS_ID]
    slot_labels: List[int] = [-100]
    word_first_positions: List[int] = []

    limit = max_seq_len - 1  # Chừa 1 chỗ cuối cho [SEP]
    for idx, word in enumerate(words):
        pieces: List[int] = list(sp.encode_as_ids(word.lower()))
        if not pieces:
            pieces = [UNK_ID]

        if len(input_ids) + len(pieces) > limit:
            break

        first_pos = len(input_ids)
        word_first_positions.append(first_pos)

        for sub_i, pid in enumerate(pieces):
            input_ids.append(int(pid))
            if sub_i == 0 and word_slot_ids is not None:
                slot_labels.append(int(word_slot_ids[idx]))
            else:
                slot_labels.append(-100)

    input_ids.append(SEP_ID)
    slot_labels.append(-100)
    attention_mask = [1] * len(input_ids)
    return input_ids, attention_mask, slot_labels, word_first_positions

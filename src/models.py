import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import INDOBERT_MODEL, LABELS


class BiLSTMClassifier(nn.Module):
    """BiLSTM classifier with trainable random embeddings and masked max-pooling.

    Sequences are packed before the LSTM so the backward direction starts at the last
    real token, not at padding. This makes the output independent of the padding length.
    """

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 300,
        hidden: int = 128,
        layers: int = 1,
        dropout: float = 0.3,
        n_classes: int = len(LABELS),
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            emb_dim,
            hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = (input_ids != 0).long()

        emb = self.embedding(input_ids)
        n_tokens = attention_mask.sum(dim=1)
        lengths = n_tokens.clamp(min=1).cpu()

        packed = pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=input_ids.size(1))

        mask = attention_mask.unsqueeze(-1).bool()
        out = out.masked_fill(~mask, -1e9)
        pooled, _ = out.max(dim=1)
        # Rows with no real token (empty text) would otherwise pool to -1e9
        pooled = torch.where((n_tokens > 0).unsqueeze(-1), pooled, torch.zeros_like(pooled))
        logits = self.fc(self.dropout(pooled))
        return logits


def load_indobert_tokenizer(model_name: str = INDOBERT_MODEL):
    """Use the local cache when available, otherwise download."""
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(model_name)


def build_indobert(
    freeze_encoder: bool = False, model_name: str = INDOBERT_MODEL, n_classes: int = len(LABELS)
):
    """Load IndoBERT sequence classifier and optionally freeze encoder parameters."""
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=n_classes, local_files_only=True
        )
    except OSError:
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=n_classes)
    if freeze_encoder:
        for name, param in model.named_parameters():
            if name.startswith("bert."):
                param.requires_grad = False
    return model

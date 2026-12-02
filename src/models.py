import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification

from src.config import INDOBERT_MODEL, LABELS


class BiLSTMClassifier(nn.Module):
    """BiLSTM classifier with trainable random embeddings and masked max-pooling."""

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
        emb = self.embedding(input_ids)
        out, _ = self.lstm(emb)

        if attention_mask is None:
            attention_mask = (input_ids != 0).long()

        mask = attention_mask.unsqueeze(-1).bool()
        out = out.masked_fill(~mask, -1e9)
        pooled, _ = out.max(dim=1)
        logits = self.fc(self.dropout(pooled))
        return logits


def build_indobert(
    freeze_encoder: bool = False, model_name: str = INDOBERT_MODEL, n_classes: int = len(LABELS)
):
    """Load IndoBERT sequence classifier and optionally freeze encoder parameters."""
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=n_classes)
    if freeze_encoder:
        for name, param in model.named_parameters():
            if name.startswith("bert."):
                param.requires_grad = False
    return model

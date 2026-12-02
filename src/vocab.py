from collections import Counter
import torch


class Vocab:
    """Word vocabulary for BiLSTM built strictly from training texts."""

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    PAD_ID = 0
    UNK_ID = 1

    def __init__(self, min_freq: int = 2, max_len: int = 128):
        self.min_freq = min_freq
        self.max_len = max_len
        self.itos: list[str] = [self.PAD_TOKEN, self.UNK_TOKEN]
        self.stoi: dict[str, int] = {self.PAD_TOKEN: self.PAD_ID, self.UNK_TOKEN: self.UNK_ID}

    def build(self, texts: list[str]) -> "Vocab":
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(text.split())

        self.itos = [self.PAD_TOKEN, self.UNK_TOKEN]
        self.stoi = {self.PAD_TOKEN: self.PAD_ID, self.UNK_TOKEN: self.UNK_ID}

        for token, freq in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
            if freq >= self.min_freq and token not in self.stoi:
                self.stoi[token] = len(self.itos)
                self.itos.append(token)
        return self

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        limit = max_len if max_len is not None else self.max_len
        tokens = text.split()[:limit]
        return [self.stoi.get(tok, self.UNK_ID) for tok in tokens]

    def encode_batch(
        self, texts: list[str], max_len: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = [self.encode(t, max_len=max_len) for t in texts]
        batch_max = max((len(seq) for seq in encoded), default=1)
        batch_max = max(batch_max, 1)

        input_ids = torch.full((len(encoded), batch_max), self.PAD_ID, dtype=torch.long)
        attention_mask = torch.zeros((len(encoded), batch_max), dtype=torch.long)

        for i, seq in enumerate(encoded):
            if seq:
                input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                attention_mask[i, : len(seq)] = 1

        return input_ids, attention_mask

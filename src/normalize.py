from collections import Counter
from collections.abc import Iterable
from pathlib import Path
import pandas as pd

from src.config import SLANG_EXCLUDE, SLANG_MIN_LEN


class SlangNormalizer:
    """Normalize Indonesian slang tokens using Kamus Alay lexicon.

    Tokens shorter than ``min_slang_len`` and tokens in ``exclude`` are never replaced,
    because the lexicon maps many short or ambiguous tokens wrongly (see src/config.py).
    Pass ``min_slang_len=1`` and ``exclude=()`` to get the raw lexicon behaviour.
    """

    def __init__(
        self,
        lexicon_csv: str | Path,
        min_slang_len: int = SLANG_MIN_LEN,
        exclude: Iterable[str] = SLANG_EXCLUDE,
    ):
        df = pd.read_csv(lexicon_csv)
        df = df.dropna(subset=["slang", "formal"])
        df["slang"] = df["slang"].astype(str).str.strip()
        df["formal"] = df["formal"].astype(str).str.strip()

        # Keep only entries where formal != slang and neither is empty
        df = df[(df["slang"] != "") & (df["formal"] != "") & (df["slang"] != df["formal"])]

        # Drop short or explicitly excluded slang tokens
        excluded = set(exclude)
        df = df[(df["slang"].str.len() >= min_slang_len) & (~df["slang"].isin(excluded))]

        # If a slang has multiple rows, pick the most frequent formal mapping
        counts = df.groupby(["slang", "formal"]).size().reset_index(name="cnt")
        counts = counts.sort_values(["slang", "cnt", "formal"], ascending=[True, False, True])
        best = counts.drop_duplicates(subset=["slang"], keep="first")

        self.mapping: dict[str, str] = dict(zip(best["slang"], best["formal"]))

    def __call__(self, text: str) -> str:
        tokens = text.split()
        normalized = [self.mapping.get(tok, tok) for tok in tokens]
        return " ".join(normalized)

    def stats(self, texts: list[str]) -> dict:
        token_total = 0
        token_changed = 0
        mapping_counts: Counter[tuple[str, str]] = Counter()

        for text in texts:
            tokens = text.split()
            token_total += len(tokens)
            for tok in tokens:
                if tok in self.mapping:
                    formal = self.mapping[tok]
                    token_changed += 1
                    mapping_counts[(tok, formal)] += 1

        pct_changed = (token_changed / token_total * 100.0) if token_total > 0 else 0.0
        top_mappings = [
            {"slang": slang, "formal": formal, "count": count}
            for (slang, formal), count in mapping_counts.most_common(20)
        ]
        return {
            "token_total": token_total,
            "token_changed": token_changed,
            "pct_changed": pct_changed,
            "top_mappings": top_mappings,
        }

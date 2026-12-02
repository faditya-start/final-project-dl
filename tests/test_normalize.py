from src.config import LEXICON_PATH
from src.normalize import SlangNormalizer


def test_slang_normalizer_basic():
    norm = SlangNormalizer(LEXICON_PATH)
    out = norm("gue gak suka banget , 100 !")
    tokens = out.split()
    # Punctuation and numbers preserved
    assert tokens[-2] == "100"
    assert tokens[-1] == "!"
    assert "," in tokens
    # Slang replaced (e.g. gak -> enggak)
    assert "gak" not in tokens
    assert "enggak" in tokens

    s = norm.stats(["gue gak suka", "suka banget"])
    assert s["token_total"] == 5
    assert s["token_changed"] >= 1
    assert 0.0 <= s["pct_changed"] <= 100.0
    assert isinstance(s["top_mappings"], list)

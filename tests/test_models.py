import torch

from src.config import LEXICON_PATH
from src.models import BiLSTMClassifier
from src.normalize import SlangNormalizer


def _pad(seq, length):
    ids = torch.zeros(1, length, dtype=torch.long)
    ids[0, : len(seq)] = torch.tensor(seq)
    mask = torch.zeros(1, length, dtype=torch.long)
    mask[0, : len(seq)] = 1
    return ids, mask


def test_bilstm_output_independent_of_padding_length():
    torch.manual_seed(0)
    model = BiLSTMClassifier(vocab_size=20, emb_dim=8, hidden=6).eval()
    seq = [5, 6, 7]
    short_ids, short_mask = _pad(seq, 3)
    long_ids, long_mask = _pad(seq, 12)
    with torch.no_grad():
        a = model(short_ids, short_mask)
        b = model(long_ids, long_mask)
    assert torch.allclose(a, b, atol=1e-5)


def test_bilstm_batch_matches_single_examples():
    torch.manual_seed(0)
    model = BiLSTMClassifier(vocab_size=20, emb_dim=8, hidden=6).eval()
    seqs = [[5, 6, 7, 8, 9], [3, 4], [10]]
    ids = torch.zeros(3, 5, dtype=torch.long)
    mask = torch.zeros(3, 5, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    with torch.no_grad():
        batch_out = model(ids, mask)
        single = torch.cat([model(*_pad(s, len(s))) for s in seqs])
    assert torch.allclose(batch_out, single, atol=1e-5)


def test_bilstm_empty_text_gives_finite_logits():
    model = BiLSTMClassifier(vocab_size=20, emb_dim=8, hidden=6).eval()
    ids = torch.zeros(1, 4, dtype=torch.long)
    mask = torch.zeros(1, 4, dtype=torch.long)
    with torch.no_grad():
        out = model(ids, mask)
    assert torch.isfinite(out).all()


def test_slang_exclusions_keep_ambiguous_tokens():
    norm = SlangNormalizer(LEXICON_PATH)
    # Short tokens, names and standard words are left alone
    for tok in ["bca", "to", "in", "it", "si", "pan", "kaya", "minta", "sma", "dah"]:
        assert norm(tok) == tok
    # Real slang is still normalized
    assert norm("gak") == "enggak"
    assert norm("nyobain") != "nyobain"


def test_raw_lexicon_option_restores_old_behaviour():
    raw = SlangNormalizer(LEXICON_PATH, min_slang_len=1, exclude=())
    assert raw("bca") == "baca"


def test_env_info_reports_dirty_flag_from_any_cwd(tmp_path, monkeypatch):
    from src.train import get_env_info

    monkeypatch.chdir(tmp_path)
    info = get_env_info()
    assert info["git_commit"] != "unknown"
    assert isinstance(info["git_dirty_src"], bool)

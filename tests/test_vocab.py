from src.vocab import Vocab


def test_vocab_built_from_train_only():
    train_texts = ["makanan enak sekali", "makanan kurang enak", "pelayanan ramah"]
    val_texts = ["unikvaltoken makanan", "lainval"]
    test_texts = ["uniktesttoken enak", "laintest"]

    vocab = Vocab(min_freq=2, max_len=128).build(train_texts)

    assert vocab.stoi["<pad>"] == 0
    assert vocab.stoi["<unk>"] == 1
    assert "makanan" in vocab.stoi
    assert "enak" in vocab.stoi
    # Frequency 1 in train should not be included
    assert "sekali" not in vocab.stoi
    # Tokens only in val/test must not be in vocab
    assert "unikvaltoken" not in vocab.stoi
    assert "uniktesttoken" not in vocab.stoi

    encoded = vocab.encode("makanan unikvaltoken")
    assert encoded[0] == vocab.stoi["makanan"]
    assert encoded[1] == vocab.UNK_ID

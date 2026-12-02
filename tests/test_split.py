import pandas as pd
import pytest

from src.config import LABELS, SMSA_DIR, SPLIT_PATH
from src.data import build_split, load_raw, load_split


def test_split_no_leakage_and_stratified(tmp_path):
    split_file = tmp_path / "split_indices.csv"
    summary = build_split(smsa_dir=SMSA_DIR, split_path=split_file, seed=42)
    assert split_file.exists()

    train_df, val_df, test_df = load_split(smsa_dir=SMSA_DIR, split_path=split_file)

    # Row counts match summary
    assert len(train_df) == summary["train_count"]
    assert len(val_df) == summary["val_count"]
    assert len(test_df) == summary["test_count"]
    assert len(train_df) + len(val_df) + len(test_df) == summary["total_clean"]

    # No id or text appears in two splits
    train_ids, val_ids, test_ids = set(train_df["id"]), set(val_df["id"]), set(test_df["id"])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    train_texts, val_texts, test_texts = (
        set(train_df["text"]),
        set(val_df["text"]),
        set(test_df["text"]),
    )
    assert train_texts.isdisjoint(val_texts)
    assert train_texts.isdisjoint(test_texts)
    assert val_texts.isdisjoint(test_texts)

    # Label proportions in each split differ < 1 percentage point from overall clean dataset
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    overall_props = all_df["label"].value_counts(normalize=True)

    for split_df in (train_df, val_df, test_df):
        props = split_df["label"].value_counts(normalize=True)
        for lbl in LABELS:
            diff_pp = abs(props[lbl] - overall_props[lbl]) * 100.0
            assert diff_pp < 1.0, f"Label {lbl} differs by {diff_pp:.3f} pp"


def test_raw_count():
    raw_df = load_raw(SMSA_DIR)
    assert len(raw_df) == 12260
    assert set(raw_df["label"].unique()) == set(LABELS)

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import SMSA_DIR, SPLIT_PATH, SPLIT_SEED


def load_raw(smsa_dir: Path | str = SMSA_DIR) -> pd.DataFrame:
    """Load and concatenate train_preprocess.tsv and valid_preprocess.tsv with 0..N-1 ids."""
    smsa_dir = Path(smsa_dir)
    train_path = smsa_dir / "train_preprocess.tsv"
    valid_path = smsa_dir / "valid_preprocess.tsv"

    train_df = pd.read_csv(
        train_path, sep="\t", header=None, names=["text", "label"], quoting=3, keep_default_na=False
    )
    valid_df = pd.read_csv(
        valid_path, sep="\t", header=None, names=["text", "label"], quoting=3, keep_default_na=False
    )

    df = pd.concat([train_df, valid_df], ignore_index=True)
    df.insert(0, "id", range(len(df)))
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.strip()
    return df


def build_split(
    smsa_dir: Path | str = SMSA_DIR,
    split_path: Path | str = SPLIT_PATH,
    seed: int = SPLIT_SEED,
) -> dict:
    """Deduplicate exact texts and create 80/10/10 stratified split saved to split_indices.csv."""
    raw_df = load_raw(smsa_dir)
    total_raw = len(raw_df)

    # Identify exact text duplicates
    label_nunique = raw_df.groupby("text")["label"].transform("nunique")
    conflicting_mask = label_nunique > 1
    conflicting_rows_removed = int(conflicting_mask.sum())
    conflicting_texts = int(raw_df.loc[conflicting_mask, "text"].nunique())

    clean_df = raw_df.loc[~conflicting_mask].copy()
    before_same_dedup = len(clean_df)
    clean_df = clean_df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    same_label_dups_removed = int(before_same_dedup - len(clean_df))

    # Two-stage stratified 80 / 10 / 10 split
    train_df, temp_df = train_test_split(
        clean_df, test_size=0.2, stratify=clean_df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df["label"], random_state=seed
    )

    train_part = train_df[["id", "label"]].assign(split="train")
    val_part = val_df[["id", "label"]].assign(split="val")
    test_part = test_df[["id", "label"]].assign(split="test")

    split_df = pd.concat([train_part, val_part, test_part], ignore_index=True)
    split_df = split_df.sort_values("id").reset_index(drop=True)

    split_path = Path(split_path)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(split_path, index=False)

    return {
        "total_raw": total_raw,
        "conflicting_texts": conflicting_texts,
        "conflicting_rows_removed": conflicting_rows_removed,
        "same_label_dups_removed": same_label_dups_removed,
        "total_clean": len(clean_df),
        "train_count": len(train_df),
        "val_count": len(val_df),
        "test_count": len(test_df),
    }


def load_split(
    smsa_dir: Path | str = SMSA_DIR,
    split_path: Path | str = SPLIT_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, val, test DataFrames (columns: id, text, label) from raw data and split_indices.csv."""
    raw_df = load_raw(smsa_dir)
    split_df = pd.read_csv(split_path)

    merged = split_df.merge(raw_df[["id", "text", "label"]], on="id", how="left", suffixes=("", "_raw"))
    if (merged["label"] != merged["label_raw"]).any():
        raise ValueError("Label mismatch between split_indices.csv and raw data!")

    cols = ["id", "text", "label"]
    train_df = merged.loc[merged["split"] == "train", cols].reset_index(drop=True)
    val_df = merged.loc[merged["split"] == "val", cols].reset_index(drop=True)
    test_df = merged.loc[merged["split"] == "test", cols].reset_index(drop=True)
    return train_df, val_df, test_df

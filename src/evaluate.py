import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.config import LABELS


def metrics(y_true: list[int] | np.ndarray, y_pred: list[int] | np.ndarray) -> dict:
    """Compute accuracy, macro_f1, per_class P/R/F1, and confusion matrix."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))

    p, r, f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=list(range(len(LABELS))), zero_division=0
    )
    per_class = {
        label: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f1[i]),
        }
        for i, label in enumerate(LABELS)
    }
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(len(LABELS)))).tolist()

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def bootstrap_diff(
    y_true: list[int] | np.ndarray,
    pred_a: list[int] | np.ndarray,
    pred_b: list[int] | np.ndarray,
    n: int = 1000,
    seed: int = 0,
) -> dict:
    """Paired bootstrap 95% CI for macro-F1 difference (pred_a - pred_b)."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    pred_a_arr = np.asarray(pred_a, dtype=np.int64)
    pred_b_arr = np.asarray(pred_b, dtype=np.int64)

    rng = np.random.default_rng(seed)
    size = len(y_true_arr)
    diffs = np.empty(n, dtype=np.float64)

    for i in range(n):
        idx = rng.integers(0, size, size=size)
        f1_a = f1_score(y_true_arr[idx], pred_a_arr[idx], average="macro", zero_division=0)
        f1_b = f1_score(y_true_arr[idx], pred_b_arr[idx], average="macro", zero_division=0)
        diffs[i] = f1_a - f1_b

    return {
        "mean_diff": float(np.mean(diffs)),
        "ci95_low": float(np.percentile(diffs, 2.5)),
        "ci95_high": float(np.percentile(diffs, 97.5)),
    }


def save_run(path: str | Path, run: dict) -> None:
    """Save a run result dictionary as formatted JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(run, f, indent=2, ensure_ascii=False)


def load_runs(runs_dir: str | Path) -> pd.DataFrame:
    """Load all E*_seed*.json files from runs_dir into a summary DataFrame."""
    runs_dir = Path(runs_dir)
    rows = []
    for json_path in sorted(runs_dir.glob("E*_seed*.json")):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = data.get("config", {})
        val = data.get("val", {})
        test = data.get("test", {})
        per_cls = test.get("per_class", {})
        rows.append(
            {
                "id": data["id"],
                "seed": data["seed"],
                "model": cfg.get("model"),
                "slang_norm": cfg.get("slang_norm"),
                "loss": cfg.get("loss"),
                "freeze": cfg.get("freeze", False),
                "best_epoch": data.get("best_epoch"),
                "val_macro_f1": val.get("macro_f1"),
                "val_accuracy": val.get("accuracy"),
                "test_macro_f1": test.get("macro_f1"),
                "test_accuracy": test.get("accuracy"),
                "f1_negative": per_cls.get("negative", {}).get("f1"),
                "f1_neutral": per_cls.get("neutral", {}).get("f1"),
                "f1_positive": per_cls.get("positive", {}).get("f1"),
                "train_seconds": data.get("train_seconds"),
                "path": str(json_path),
            }
        )
    return pd.DataFrame(rows)

from pathlib import Path

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}

SEEDS = [42, 43, 44]
SPLIT_SEED = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
SMSA_DIR = DATA_RAW_DIR / "smsa"
LEXICON_PATH = DATA_RAW_DIR / "colloquial-indonesian-lexicon.csv"

RESULTS_DIR = ROOT_DIR / "results"
SPLIT_PATH = RESULTS_DIR / "split_indices.csv"
RUNS_DIR = RESULTS_DIR / "runs"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

INDOBERT_MODEL = "indobenchmark/indobert-base-p1"

BILSTM_DEFAULTS = {
    "model": "bilstm",
    "emb_dim": 300,
    "hidden": 128,
    "layers": 1,
    "dropout": 0.3,
    "lr": 1e-3,
    "batch": 64,
    "epochs": 20,
    "patience": 3,
    "max_len": 128,
    "grad_clip": 1.0,
    "fp16": False,
}

INDOBERT_FULL_DEFAULTS = {
    "model": "indobert",
    "freeze": False,
    "lr": 2e-5,
    "weight_decay": 0.01,
    "batch": 16,
    "epochs": 4,
    "patience": 4,
    "warmup_ratio": 0.1,
    "max_len": 128,
    "grad_clip": 1.0,
    "fp16": True,
}

INDOBERT_FROZEN_DEFAULTS = {
    "model": "indobert",
    "freeze": True,
    "lr": 1e-3,
    "weight_decay": 0.01,
    "batch": 32,
    "epochs": 10,
    "patience": 3,
    "warmup_ratio": 0.0,
    "max_len": 128,
    "grad_clip": 1.0,
    "fp16": True,
}

import copy
import random
import subprocess
import time
import numpy as np
import torch
from sklearn.metrics import f1_score

from src.config import ROOT_DIR


def set_seed(seed: int) -> None:
    """Set random seed for Python, NumPy, and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_env_info() -> dict:
    """Collect runtime environment metadata for run JSON."""
    git_commit = "unknown"
    git_dirty = None
    try:
        git_commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, cwd=ROOT_DIR
            )
            .decode("utf-8")
            .strip()
        )
        # True when tracked source files differ from HEAD, so the commit hash alone
        # does not identify the code that produced the run.
        git_dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no", "--", "src"],
                stderr=subprocess.DEVNULL,
                cwd=ROOT_DIR,
            )
            .decode("utf-8")
            .strip()
        )
    except Exception:
        pass

    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "none",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "git_commit": git_commit,
        "git_dirty_src": git_dirty,
    }


def class_weights(train_labels: list[int] | np.ndarray, n_classes: int = 3) -> torch.Tensor:
    """Compute inverse-frequency class weights w_c = N / (K * n_c) from training labels."""
    labels_arr = np.asarray(train_labels, dtype=np.int64)
    n_total = len(labels_arr)
    counts = np.bincount(labels_arr, minlength=n_classes).astype(np.float64)
    weights = n_total / (n_classes * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


def _forward_logits(model, batch: dict, device: torch.device) -> torch.Tensor:
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    return out.logits if hasattr(out, "logits") else out


@torch.no_grad()
def predict_loader(model, loader, device: torch.device, fp16: bool = False):
    """Run inference on a DataLoader and return (y_true, y_pred, avg_loss)."""
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    total_items = 0
    ce = torch.nn.CrossEntropyLoss()

    use_amp = fp16 and device.type == "cuda"
    for batch in loader:
        labels = batch["labels"].to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = _forward_logits(model, batch, device)
            loss = ce(logits, labels)

        total_loss += loss.item() * labels.size(0)
        total_items += labels.size(0)
        preds = logits.argmax(dim=-1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(total_items, 1)
    return all_labels, all_preds, avg_loss


def fit(
    model,
    loaders: dict,
    loss_fn,
    optimizer,
    scheduler=None,
    epochs: int = 10,
    patience: int = 3,
    device: str | torch.device = "cpu",
    fp16: bool = False,
    grad_clip: float = 1.0,
    grad_accum: int = 1,
):
    """Generic training loop for BiLSTM and IndoBERT with validation macro-F1 early stopping."""
    device = torch.device(device)
    model.to(device)
    use_amp = fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history = []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_items = 0
        optimizer.zero_grad(set_to_none=True)

        train_loader = loaders["train"]
        for step, batch in enumerate(train_loader, start=1):
            labels = batch["labels"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = _forward_logits(model, batch, device)
                loss = loss_fn(logits, labels)
                scaled_loss = loss / grad_accum

            scaler.scale(scaled_loss).backward()

            if step % grad_accum == 0 or step == len(train_loader):
                if grad_clip is not None and grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()

            train_loss_sum += loss.item() * labels.size(0)
            train_items += labels.size(0)

        train_loss = train_loss_sum / max(train_items, 1)

        # Validation
        model.eval()
        val_preds = []
        val_labels = []
        val_loss_sum = 0.0
        val_items = 0
        with torch.no_grad():
            for batch in loaders["val"]:
                labels = batch["labels"].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = _forward_logits(model, batch, device)
                    v_loss = loss_fn(logits, labels)
                val_loss_sum += v_loss.item() * labels.size(0)
                val_items += labels.size(0)
                val_preds.extend(logits.argmax(dim=-1).cpu().tolist())
                val_labels.extend(labels.cpu().tolist())

        val_loss = val_loss_sum / max(val_items, 1)
        val_macro_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_macro_f1": round(val_macro_f1, 6),
            }
        )

        if val_macro_f1 > best_f1:
            best_f1 = val_macro_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if patience is not None and no_improve >= patience:
                break

    train_seconds = round(time.perf_counter() - t0, 2)
    model.load_state_dict(best_state)
    return model, history, best_epoch, train_seconds

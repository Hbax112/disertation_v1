from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from src.data_utils import compute_metrics, get_device, set_seed
from src.models import build_nn_model, build_riemannian_model

DEFAULT_HPARAMS: dict[str, dict] = {
    "EEGNet": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 32, "max_epochs": 150, "patience": 30},
    "ShallowConvNet": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 32, "max_epochs": 120, "patience": 25},
    "EEGConformer": {"lr": 5e-4, "weight_decay": 1e-3, "batch_size": 32, "max_epochs": 120, "patience": 25},
}


def _copy_state_dict_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train_nn(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    device: torch.device,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    val_ratio: float = 0.15,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    max_epochs: int = 120,
    patience: int = 20,
    seed: int = 42,
) -> nn.Module:
    """Train a PyTorch EEG decoder with AdamW, cosine LR decay, and early stopping."""
    set_seed(seed)
    model = model.to(device)

    # Create internal stratified validation split if not explicitly provided
    if X_val is None and val_ratio > 0.0 and len(X_train) >= 16 and len(np.unique(y_train)) == 2:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        tr_idx, val_idx = next(splitter.split(X_train, y_train))
        X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
        X_va, y_va = X_train[val_idx], y_train[val_idx]
    else:
        X_tr, y_tr = X_train, y_train
        X_va, y_va = X_val, y_val

    eff_batch = min(batch_size, len(X_tr))
    drop_last = len(X_tr) > eff_batch and (len(X_tr) % eff_batch == 1)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).long()),
        batch_size=eff_batch,
        shuffle=True,
        drop_last=drop_last,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    best_loss = float("inf")
    best_state = _copy_state_dict_cpu(model)
    no_improve = 0

    for _ in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if X_va is not None and len(X_va) > 0:
            model.eval()
            with torch.no_grad():
                xv = torch.from_numpy(X_va).float().to(device)
                yv = torch.from_numpy(y_va).long().to(device)
                val_loss = float(criterion(model(xv), yv).item())

            if val_loss < best_loss - 1e-4:
                best_loss = val_loss
                best_state = _copy_state_dict_cpu(model)
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    if X_va is not None and len(X_va) > 0:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_nn(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched inference and return (predicted_labels, class_1_probabilities)."""
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X).float()), batch_size=batch_size, shuffle=False)
    preds, probs = [], []
    for (xb,) in loader:
        logits = model(xb.to(device))
        p = torch.softmax(logits, dim=-1).cpu().numpy()
        preds.append(np.argmax(p, axis=-1))
        probs.append(p[:, 1])
    return np.concatenate(preds), np.concatenate(probs)


def fit_and_evaluate(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42,
    device: torch.device | None = None,
    pretrained_state: dict[str, torch.Tensor] | None = None,
    hparams: dict | None = None,
    val_ratio: float = 0.15,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    return_state: bool = False,
) -> dict:
    """Unified train-and-evaluate entry point for both Riemannian and neural models."""
    set_seed(seed)

    if model_name == "RiemannianTS":
        clf = build_riemannian_model(seed=seed)
        clf.fit(X_train.astype(np.float64), y_train)
        X_te64 = X_test.astype(np.float64)
        y_pred = clf.predict(X_te64)
        y_prob = clf.predict_proba(X_te64)[:, 1]
        metrics = compute_metrics(y_test, y_pred, y_prob)
        return {"metrics": metrics, "y_pred": y_pred, "y_prob": y_prob}

    dev = device or get_device()
    cfg = {**DEFAULT_HPARAMS[model_name], **(hparams or {})}
    n_chans, n_times = X_train.shape[1], X_train.shape[2]

    model = build_nn_model(model_name, n_chans=n_chans, n_times=n_times, n_outputs=2)
    if pretrained_state is not None:
        model.load_state_dict(pretrained_state)

    model = train_nn(
        model=model,
        X_train=X_train,
        y_train=y_train,
        device=dev,
        X_val=X_val,
        y_val=y_val,
        val_ratio=val_ratio,
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
        batch_size=cfg["batch_size"],
        max_epochs=cfg["max_epochs"],
        patience=cfg["patience"],
        seed=seed,
    )

    y_pred, y_prob = predict_nn(model, X_test, device=dev)
    metrics = compute_metrics(y_test, y_pred, y_prob)
    out = {"metrics": metrics, "y_pred": y_pred, "y_prob": y_prob}
    if return_state:
        out["state_dict"] = _copy_state_dict_cpu(model)
    return out
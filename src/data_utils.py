from pathlib import Path
import random
import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score

#PROCESSED_DIR = Path("data/processed")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# 10 sensorimotor channels shared across all 3 datasets
COMMON_10_CHANNELS = [
    "FZ", "FC3", "FCZ", "FC4",
    "C3", "CZ", "C4",
    "CP3", "CP4", "PZ",
]

# All 29 active EEG channels shared between Stroke (Liu 2024) and PhysioNet
COMMON_29_CHANNELS = [
    "FP1", "FP2", "FZ", "F3", "F4", "F7", "F8", "FCZ", "FC3", "FC4",
    "FT7", "FT8", "CZ", "C3", "C4", "T7", "T8",
    "CP3", "CP4", "TP7", "TP8", "PZ", "P3", "P4", "P7", "P8", "OZ", "O1", "O2",
]


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return the best available compute device (MPS on Apple Silicon, CUDA, or CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_dataset(name: str, channels: list[str] | None = None) -> dict:
    """Load a preprocessed .npz dataset and optionally select/reorder EEG channels."""
    path = PROCESSED_DIR / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {path}")

    npz = np.load(path, allow_pickle=False)
    X = npz["X"].astype(np.float32)
    y = npz["y"].astype(np.int64)
    subjects = npz["subjects"].astype(str)
    ch_names = [str(c) for c in npz["ch_names"]]
    sfreq = int(npz["sfreq"])

    if channels is not None:
        missing = [c for c in channels if c not in ch_names]
        if missing:
            raise ValueError(f"Channels {missing} not present in {name}")
        idx = [ch_names.index(c) for c in channels]
        X = X[:, idx, :]
        ch_names = list(channels)

    out = {"X": X, "y": y, "subjects": subjects, "ch_names": ch_names, "sfreq": sfreq}
    if "sessions" in npz.files:
        out["sessions"] = npz["sessions"].astype(str)
    return out


def compute_ea_matrix(X: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute the Euclidean Alignment whitening matrix R_bar^(-1/2) from trials (N, C, T)."""
    X64 = X.astype(np.float64, copy=False)
    # Mean sample covariance across trials: (C, C)
    covs = np.einsum("nct,ndt->ncd", X64, X64) / X64.shape[-1]
    r_bar = np.mean(covs, axis=0)
    r_bar = 0.5 * (r_bar + r_bar.T)

    eigvals, eigvecs = np.linalg.eigh(r_bar)
    eigvals = np.clip(eigvals, a_min=eps, a_max=None)
    r_inv_sqrt = (eigvecs / np.sqrt(eigvals)) @ eigvecs.T
    return r_inv_sqrt.astype(np.float32)


def apply_ea(X: np.ndarray, r_inv_sqrt: np.ndarray) -> np.ndarray:
    """Apply a precomputed Euclidean Alignment matrix to EEG trials (N, C, T)."""
    return np.einsum("ij,njt->nit", r_inv_sqrt, X).astype(np.float32)


def align_per_subject(X: np.ndarray, subjects: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Apply unsupervised Euclidean Alignment independently for each subject."""
    X_aligned = np.empty_like(X, dtype=np.float32)
    for subj in np.unique(subjects):
        mask = subjects == subj
        r_inv_sqrt = compute_ea_matrix(X[mask], eps=eps)
        X_aligned[mask] = apply_ea(X[mask], r_inv_sqrt)
    return X_aligned


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute standard binary BCI decoding metrics."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }
    if y_prob is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    return metrics
from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.data_utils import (
    COMMON_29_CHANNELS,
    align_per_subject,
    apply_ea,
    compute_ea_matrix,
    compute_metrics,
    get_device,
    load_dataset,
)
from src.models import MODEL_NAMES
from src.trainer import fit_and_evaluate

RESULTS_DIR = Path("results")


def print_summary_table(df: pd.DataFrame, title: str) -> None:
    """Print mean ± std metrics aggregated across subjects for each model."""
    print(f"\n=== {title} ===")
    for model_name in MODEL_NAMES:
        sub = df[df["model"] == model_name]
        if sub.empty:
            continue
        print(
            f"  {model_name:15s} | "
            f"Acc={sub['accuracy'].mean():.3f}±{sub['accuracy'].std():.3f} | "
            f"F1={sub['f1_macro'].mean():.3f}±{sub['f1_macro'].std():.3f} | "
            f"Kappa={sub['kappa'].mean():.3f}±{sub['kappa'].std():.3f} | "
            f"AUC={sub['roc_auc'].mean():.3f}±{sub['roc_auc'].std():.3f}"
        )


def run_bci_iv_2a_within_subject(seed: int = 42) -> pd.DataFrame:
    """Within-subject cross-session (T -> E) evaluation on BCI Competition IV-2a."""
    print("\n[Experiment 1A] BCI Competition IV-2a (Within-Subject T -> E, 22 ch, 9 subjects)")
    ds = load_dataset("healthy_bci_iv_2a")
    device = get_device()
    subjects = sorted(np.unique(ds["subjects"]))
    rows = []

    t_start = time.time()
    for subj in subjects:
        m_tr = (ds["subjects"] == subj) & (ds["sessions"] == "T")
        m_te = (ds["subjects"] == subj) & (ds["sessions"] == "E")

        # Unsupervised Euclidean Alignment independently per session (zero label leakage)
        X_tr = apply_ea(ds["X"][m_tr], compute_ea_matrix(ds["X"][m_tr]))
        X_te = apply_ea(ds["X"][m_te], compute_ea_matrix(ds["X"][m_te]))
        y_tr, y_te = ds["y"][m_tr], ds["y"][m_te]

        subj_scores = []
        for model_name in MODEL_NAMES:
            res = fit_and_evaluate(
                model_name=model_name,
                X_train=X_tr,
                y_train=y_tr,
                X_test=X_te,
                y_test=y_te,
                seed=seed,
                device=device,
            )
            m = res["metrics"]
            rows.append(
                {
                    "dataset": "healthy_bci_iv_2a",
                    "protocol": "within_subject_T_to_E",
                    "n_channels": X_tr.shape[1],
                    "model": model_name,
                    "subject": subj,
                    "n_trials": len(y_te),
                    "accuracy": m["accuracy"],
                    "f1_macro": m["f1_macro"],
                    "kappa": m["kappa"],
                    "roc_auc": m.get("roc_auc", np.nan),
                }
            )
            subj_scores.append(f"{model_name}={m['accuracy']:.3f}")
        print(f"  {subj}: " + " | ".join(subj_scores))

    df = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "exp1_bci_iv_2a_within_subject.csv"
    df.to_csv(out_path, index=False)
    print_summary_table(df, f"BCI IV-2a Summary (elapsed {time.time() - t_start:.1f}s)")
    print(f"Saved: {out_path}")
    return df


def run_physionet_cross_subject(seed: int = 42, n_splits: int = 5) -> pd.DataFrame:
    """Subject-independent 5-fold GroupKFold evaluation on PhysioNet EEGMMIDB (29 ch)."""
    print(
        f"\n[Experiment 1B] PhysioNet EEGMMIDB (Cross-Subject {n_splits}-Fold GroupKFold, "
        f"29 stroke-common ch, 109 subjects)"
    )
    ds = load_dataset("healthy_physionet", channels=COMMON_29_CHANNELS)
    device = get_device()

    # Unsupervised Euclidean Alignment per subject (each subject whitened using only own unlabeled data)
    X_all = align_per_subject(ds["X"], ds["subjects"])
    y_all = ds["y"]
    subjects_all = ds["subjects"]

    gkf = GroupKFold(n_splits=n_splits)
    rng = np.random.default_rng(seed)
    rows = []

    t_start = time.time()
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_all, y_all, groups=subjects_all), start=1):
        # Subject-disjoint validation split (15% of training subjects) for neural early stopping
        tr_subjs = np.unique(subjects_all[tr_idx])
        rng_fold = np.random.default_rng(seed + fold)
        n_val_subjs = max(1, int(round(0.15 * len(tr_subjs))))
        val_subjs = set(rng_fold.choice(tr_subjs, size=n_val_subjs, replace=False))

        is_val = np.isin(subjects_all[tr_idx], list(val_subjs))
        inner_tr_idx = tr_idx[~is_val]
        inner_val_idx = tr_idx[is_val]

        X_tr_full, y_tr_full = X_all[tr_idx], y_all[tr_idx]
        X_tr_nn, y_tr_nn = X_all[inner_tr_idx], y_all[inner_tr_idx]
        X_va_nn, y_va_nn = X_all[inner_val_idx], y_all[inner_val_idx]
        X_te, y_te = X_all[te_idx], y_all[te_idx]
        te_subjs = subjects_all[te_idx]

        fold_summary = []
        for model_name in MODEL_NAMES:
            if model_name == "RiemannianTS":
                res = fit_and_evaluate(
                    model_name=model_name,
                    X_train=X_tr_full,
                    y_train=y_tr_full,
                    X_test=X_te,
                    y_test=y_te,
                    seed=seed + fold,
                )
            else:
                res = fit_and_evaluate(
                    model_name=model_name,
                    X_train=X_tr_nn,
                    y_train=y_tr_nn,
                    X_test=X_te,
                    y_test=y_te,
                    X_val=X_va_nn,
                    y_val=y_va_nn,
                    hparams={"batch_size": 64},
                    seed=seed + fold,
                    device=device,
                )

            y_pred, y_prob = res["y_pred"], res["y_prob"]
            fold_summary.append(f"{model_name}={res['metrics']['accuracy']:.3f}")

            # Log per-subject metrics for downstream paired statistical testing (N=109)
            for subj in np.unique(te_subjs):
                sm = te_subjs == subj
                m = compute_metrics(y_te[sm], y_pred[sm], y_prob[sm])
                rows.append(
                    {
                        "dataset": "healthy_physionet",
                        "protocol": f"cross_subject_{n_splits}fold",
                        "fold": fold,
                        "n_channels": X_all.shape[1],
                        "model": model_name,
                        "subject": subj,
                        "n_trials": int(np.sum(sm)),
                        "accuracy": m["accuracy"],
                        "f1_macro": m["f1_macro"],
                        "kappa": m["kappa"],
                        "roc_auc": m.get("roc_auc", np.nan),
                    }
                )

        print(f"  Fold {fold}/{n_splits} ({len(np.unique(te_subjs))} test subjs): " + " | ".join(fold_summary))

    df = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "exp1_physionet_cross_subject.csv"
    df.to_csv(out_path, index=False)
    print_summary_table(df, f"PhysioNet Cross-Subject Summary (elapsed {time.time() - t_start:.1f}s)")
    print(f"Saved: {out_path}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1: Healthy Motor Imagery Benchmarks")
    parser.add_argument("--only", choices=["all", "bci", "physionet"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.only in ("all", "bci"):
        run_bci_iv_2a_within_subject(seed=args.seed)
    if args.only in ("all", "physionet"):
        run_physionet_cross_subject(seed=args.seed)


if __name__ == "__main__":
    main()
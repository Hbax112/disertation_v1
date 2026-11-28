from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold

from src.data_utils import (
    align_per_subject,
    apply_ea,
    compute_ea_matrix,
    compute_metrics,
    get_device,
    load_dataset,
)
from src.models import MODEL_NAMES
from src.trainer import fit_and_evaluate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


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


def run_stroke_within_subject(seed: int = 42, n_splits: int = 5) -> pd.DataFrame:
    """Within-subject 5-fold Stratified CV on acute stroke patients (Liu 2024, 29 ch)."""
    print(
        f"\n[Experiment 2A] Liu 2024 Acute Stroke (Within-Subject {n_splits}-Fold Stratified CV, "
        f"29 ch, 50 patients)"
    )
    ds = load_dataset("stroke_liu2024")
    device = get_device()
    subjects = sorted(np.unique(ds["subjects"]))
    rows = []

    t_start = time.time()
    for idx, subj in enumerate(subjects, start=1):
        mask = ds["subjects"] == subj
        X_s, y_s = ds["X"][mask], ds["y"][mask]

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(skf.split(X_s, y_s))

        subj_scores = []
        for model_name in MODEL_NAMES:
            oof_true, oof_pred, oof_prob = [], [], []

            for fold, (tr_idx, te_idx) in enumerate(folds, start=1):
                # Fit EA strictly on training fold to prevent any fold leakage
                R_tr = compute_ea_matrix(X_s[tr_idx])
                X_tr = apply_ea(X_s[tr_idx], R_tr)
                X_te = apply_ea(X_s[te_idx], R_tr)
                y_tr, y_te = y_s[tr_idx], y_s[te_idx]

                res = fit_and_evaluate(
                    model_name=model_name,
                    X_train=X_tr,
                    y_train=y_tr,
                    X_test=X_te,
                    y_test=y_te,
                    hparams={"batch_size": 16} if model_name != "RiemannianTS" else None,
                    val_ratio=0.25,
                    seed=seed + fold,
                    device=device,
                )
                oof_true.append(y_te)
                oof_pred.append(res["y_pred"])
                oof_prob.append(res["y_prob"])

            y_true_all = np.concatenate(oof_true)
            y_pred_all = np.concatenate(oof_pred)
            y_prob_all = np.concatenate(oof_prob)
            m = compute_metrics(y_true_all, y_pred_all, y_prob_all)

            rows.append(
                {
                    "dataset": "stroke_liu2024",
                    "protocol": f"within_subject_{n_splits}fold",
                    "n_channels": X_s.shape[1],
                    "model": model_name,
                    "subject": subj,
                    "n_trials": len(y_true_all),
                    "accuracy": m["accuracy"],
                    "f1_macro": m["f1_macro"],
                    "kappa": m["kappa"],
                    "roc_auc": m.get("roc_auc", np.nan),
                }
            )
            subj_scores.append(f"{model_name}={m['accuracy']:.3f}")

        if idx % 5 == 0 or idx == 1 or idx == len(subjects):
            print(f"  [{idx:2d}/{len(subjects)}] {subj}: " + " | ".join(subj_scores))

    df = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "exp2_stroke_within_subject.csv"
    df.to_csv(out_path, index=False)
    print_summary_table(df, f"Stroke Within-Subject Summary (elapsed {time.time() - t_start:.1f}s)")
    print(f"Saved: {out_path}")
    return df


def run_stroke_cross_subject(seed: int = 42, n_splits: int = 5) -> pd.DataFrame:
    """Subject-independent 5-fold GroupKFold on acute stroke patients (Liu 2024, 29 ch)."""
    print(
        f"\n[Experiment 2B] Liu 2024 Acute Stroke (Cross-Subject {n_splits}-Fold GroupKFold, "
        f"29 ch, 50 patients)"
    )
    ds = load_dataset("stroke_liu2024")
    device = get_device()

    # Unsupervised Euclidean Alignment per patient (uses only each patient's unlabeled trials)
    X_all = align_per_subject(ds["X"], ds["subjects"])
    y_all = ds["y"]
    subjects_all = ds["subjects"]

    gkf = GroupKFold(n_splits=n_splits)
    rows = []

    t_start = time.time()
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_all, y_all, groups=subjects_all), start=1):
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
                    hparams={"batch_size": 32},
                    seed=seed + fold,
                    device=device,
                )

            y_pred, y_prob = res["y_pred"], res["y_prob"]
            fold_summary.append(f"{model_name}={res['metrics']['accuracy']:.3f}")

            for subj in np.unique(te_subjs):
                sm = te_subjs == subj
                m = compute_metrics(y_te[sm], y_pred[sm], y_prob[sm])
                rows.append(
                    {
                        "dataset": "stroke_liu2024",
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

        print(f"  Fold {fold}/{n_splits} ({len(np.unique(te_subjs))} test patients): " + " | ".join(fold_summary))

    df = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "exp2_stroke_cross_subject.csv"
    df.to_csv(out_path, index=False)
    print_summary_table(df, f"Stroke Cross-Subject Summary (elapsed {time.time() - t_start:.1f}s)")
    print(f"Saved: {out_path}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 2: Acute Stroke Baselines (Liu 2024)")
    parser.add_argument("--only", choices=["all", "within", "cross"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.only in ("all", "within"):
        run_stroke_within_subject(seed=args.seed)
    if args.only in ("all", "cross"):
        run_stroke_cross_subject(seed=args.seed)


if __name__ == "__main__":
    main()
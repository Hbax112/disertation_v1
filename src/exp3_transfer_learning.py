from __future__ import annotations
import argparse
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.data_utils import (
    COMMON_29_CHANNELS,
    align_per_subject,
    apply_ea,
    compute_ea_matrix,
    compute_metrics,
    get_device,
    load_dataset,
    set_seed,
)
from src.models import MODEL_NAMES, build_nn_model
from src.trainer import predict_nn, train_nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
PRETRAIN_DIR = RESULTS_DIR / "pretrained"

PRETRAIN_HPARAMS: dict[str, dict] = {
    "EEGNet": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64, "max_epochs": 150, "patience": 30},
    "ShallowConvNet": {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64, "max_epochs": 120, "patience": 25},
    "EEGConformer": {"lr": 5e-4, "weight_decay": 1e-3, "batch_size": 64, "max_epochs": 120, "patience": 25},
}

FINETUNE_HPARAMS: dict[str, dict] = {
    "EEGNet": {"lr": 2e-4, "weight_decay": 1e-3, "batch_size": 16, "max_epochs": 50, "patience": 15},
    "ShallowConvNet": {"lr": 2e-4, "weight_decay": 1e-3, "batch_size": 16, "max_epochs": 50, "patience": 15},
    "EEGConformer": {"lr": 1e-4, "weight_decay": 1e-3, "batch_size": 16, "max_epochs": 50, "patience": 15},
}


def print_summary_table(df: pd.DataFrame, title: str) -> None:
    """Print mean ± std metrics aggregated across patients for each model."""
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


def pretrain_on_physionet(seed: int = 42, force: bool = False) -> dict:
    """Pre-train all 4 models once on all 109 healthy PhysioNet subjects (29 common ch)."""
    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    riem_path = PRETRAIN_DIR / "RiemannianTS_physionet_29ch.joblib"

    all_exist = riem_path.exists() and all(
        (PRETRAIN_DIR / f"{m}_physionet_29ch.pt").exists()
        for m in MODEL_NAMES
        if m != "RiemannianTS"
    )
    if all_exist and not force:
        print("\n[Pre-training] Found existing PhysioNet checkpoints in results/pretrained/. Skipping.")
        return joblib.load(riem_path)

    print("\n[Pre-training] Training all 4 models on PhysioNet (109 healthy subjects, 29 ch, per-subject EA)")
    t_start = time.time()
    ds = load_dataset("healthy_physionet", channels=COMMON_29_CHANNELS)
    X_all = align_per_subject(ds["X"], ds["subjects"])
    y_all = ds["y"]
    subjects_all = ds["subjects"]
    device = get_device()

    # 1. RiemannianTS: fit Covariances + TangentSpace + StandardScaler + LogisticRegression on all 109 subjects
    t0 = time.time()
    cov_est = Covariances(estimator="oas")
    C_src = cov_est.fit_transform(X_all.astype(np.float64))
    ts = TangentSpace(metric="riemann")
    T_src = ts.fit_transform(C_src)
    scaler = StandardScaler()
    T_src_s = scaler.fit_transform(T_src)
    clf_zs = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    clf_zs.fit(T_src_s, y_all)

    riem_bundle = {
        "cov_est": cov_est,
        "ts": ts,
        "scaler": scaler,
        "clf_zs": clf_zs,
        "T_src_s": T_src_s.astype(np.float32),
        "y_src": y_all.astype(np.int64),
    }
    joblib.dump(riem_bundle, riem_path)
    print(f"  Pre-trained RiemannianTS on {len(y_all)} trials in {time.time() - t0:.1f}s -> {riem_path.name}")

    # 2. Neural networks: subject-disjoint 85/15 split across 109 subjects for early stopping
    unique_subjs = np.unique(subjects_all)
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(0.15 * len(unique_subjs))))
    val_subjs = set(rng.choice(unique_subjs, size=n_val, replace=False))
    is_val = np.isin(subjects_all, list(val_subjs))

    X_tr, y_tr = X_all[~is_val], y_all[~is_val]
    X_va, y_va = X_all[is_val], y_all[is_val]
    n_chans, n_times = X_all.shape[1], X_all.shape[2]
    print(f"  NN split: {len(y_tr)} train trials ({len(unique_subjs) - n_val} subjs), {len(y_va)} val trials ({n_val} subjs)")

    for model_name in MODEL_NAMES:
        if model_name == "RiemannianTS":
            continue
        t0 = time.time()
        set_seed(seed)
        cfg = PRETRAIN_HPARAMS[model_name]
        model = build_nn_model(model_name, n_chans=n_chans, n_times=n_times)
        model = train_nn(
            model=model,
            X_train=X_tr,
            y_train=y_tr,
            device=device,
            X_val=X_va,
            y_val=y_va,
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            batch_size=cfg["batch_size"],
            max_epochs=cfg["max_epochs"],
            patience=cfg["patience"],
            seed=seed,
        )
        # Check validation score on held-out healthy subjects
        vp, vpr = predict_nn(model, X_va, device=device)
        vm = compute_metrics(y_va, vp, vpr)

        ckpt_path = PRETRAIN_DIR / f"{model_name}_physionet_29ch.pt"
        torch.save(model.state_dict(), ckpt_path)
        print(
            f"  Pre-trained {model_name:15s} | Healthy Val Acc={vm['accuracy']:.3f} | "
            f"AUC={vm['roc_auc']:.3f} | {time.time() - t0:.1f}s -> {ckpt_path.name}"
        )

    print(f"[Pre-training] Complete in {time.time() - t_start:.1f}s")
    return riem_bundle


def run_zero_shot_transfer(riem_bundle: dict) -> pd.DataFrame:
    """Experiment 3A: Zero-Shot Transfer (PhysioNet 109 healthy -> Liu 2024 50 stroke, 0 calibration trials)."""
    print("\n[Experiment 3A] Zero-Shot Transfer: Healthy PhysioNet -> Acute Stroke Liu 2024 (29 ch, 50 patients)")
    t_start = time.time()
    ds = load_dataset("stroke_liu2024")
    device = get_device()

    # Unsupervised Euclidean Alignment independently per patient (zero labels used)
    X_ea = align_per_subject(ds["X"], ds["subjects"])
    y_all = ds["y"]
    subjects_all = ds["subjects"]
    n_chans, n_times = X_ea.shape[1], X_ea.shape[2]
    rows = []

    for model_name in MODEL_NAMES:
        if model_name == "RiemannianTS":
            C_tgt = riem_bundle["cov_est"].transform(X_ea.astype(np.float64))
            T_tgt = riem_bundle["ts"].transform(C_tgt)
            T_tgt_s = riem_bundle["scaler"].transform(T_tgt)
            y_pred = riem_bundle["clf_zs"].predict(T_tgt_s)
            y_prob = riem_bundle["clf_zs"].predict_proba(T_tgt_s)[:, 1]
        else:
            ckpt_path = PRETRAIN_DIR / f"{model_name}_physionet_29ch.pt"
            model = build_nn_model(model_name, n_chans=n_chans, n_times=n_times)
            model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
            model = model.to(device)
            y_pred, y_prob = predict_nn(model, X_ea, device=device)

        for subj in sorted(np.unique(subjects_all)):
            sm = subjects_all == subj
            m = compute_metrics(y_all[sm], y_pred[sm], y_prob[sm])
            rows.append(
                {
                    "dataset": "stroke_liu2024",
                    "protocol": "transfer_zeroshot_physionet_to_stroke",
                    "n_channels": n_chans,
                    "model": model_name,
                    "subject": subj,
                    "n_trials": int(np.sum(sm)),
                    "accuracy": m["accuracy"],
                    "f1_macro": m["f1_macro"],
                    "kappa": m["kappa"],
                    "roc_auc": m.get("roc_auc", np.nan),
                }
            )

    df = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "exp3_transfer_zeroshot.csv"
    df.to_csv(out_path, index=False)
    print_summary_table(df, f"Zero-Shot Transfer Summary (elapsed {time.time() - t_start:.1f}s)")
    print(f"Saved: {out_path}")
    return df


def run_few_shot_transfer(riem_bundle: dict, seed: int = 42, n_splits: int = 5) -> pd.DataFrame:
    """Experiment 3B: Few-Shot Fine-Tuning on exact same 5-fold Stratified splits as Exp 2A (32 cal. trials/fold)."""
    print(
        f"\n[Experiment 3B] Few-Shot Transfer (Fine-Tuning): PhysioNet -> Acute Stroke "
        f"({n_splits}-Fold Stratified CV, 29 ch, 50 patients)"
    )
    t_start = time.time()
    ds = load_dataset("stroke_liu2024")
    device = get_device()
    subjects = sorted(np.unique(ds["subjects"]))
    n_chans, n_times = ds["X"].shape[1], ds["X"].shape[2]

    # Pre-load neural checkpoints to CPU RAM once
    nn_states = {
        m: torch.load(PRETRAIN_DIR / f"{m}_physionet_29ch.pt", map_location="cpu", weights_only=True)
        for m in MODEL_NAMES
        if m != "RiemannianTS"
    }

    T_src_s = riem_bundle["T_src_s"]
    y_src = riem_bundle["y_src"]
    w_src = np.full(len(y_src), 100.0 / len(y_src), dtype=np.float64)

    rows = []
    for idx, subj in enumerate(subjects, start=1):
        mask = ds["subjects"] == subj
        X_s, y_s = ds["X"][mask], ds["y"][mask]

        # Exact same random_state=seed as Exp 2A for paired apples-to-apples comparison
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(skf.split(X_s, y_s))

        subj_scores = []
        for model_name in MODEL_NAMES:
            oof_true, oof_pred, oof_prob = [], [], []

            for fold, (tr_idx, te_idx) in enumerate(folds, start=1):
                # Fit EA strictly on calibration fold to prevent leakage
                R_tr = compute_ea_matrix(X_s[tr_idx])
                X_tr = apply_ea(X_s[tr_idx], R_tr)
                X_te = apply_ea(X_s[te_idx], R_tr)
                y_tr, y_te = y_s[tr_idx], y_s[te_idx]

                if model_name == "RiemannianTS":
                    C_tr = riem_bundle["cov_est"].transform(X_tr.astype(np.float64))
                    C_te = riem_bundle["cov_est"].transform(X_te.astype(np.float64))
                    T_tr_s = riem_bundle["scaler"].transform(riem_bundle["ts"].transform(C_tr))
                    T_te_s = riem_bundle["scaler"].transform(riem_bundle["ts"].transform(C_te))

                    # Balanced domain-adaptive pooling: 50% healthy prior + 50% patient calibration
                    T_comb = np.vstack([T_src_s, T_tr_s])
                    y_comb = np.concatenate([y_src, y_tr])
                    w_tgt = np.full(len(y_tr), 100.0 / len(y_tr), dtype=np.float64)
                    w_comb = np.concatenate([w_src, w_tgt])

                    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed + fold)
                    clf.fit(T_comb, y_comb, sample_weight=w_comb)
                    yp = clf.predict(T_te_s)
                    ypr = clf.predict_proba(T_te_s)[:, 1]
                else:
                    cfg = FINETUNE_HPARAMS[model_name]
                    set_seed(seed + fold)
                    model = build_nn_model(model_name, n_chans=n_chans, n_times=n_times)
                    model.load_state_dict(nn_states[model_name])
                    model = train_nn(
                        model=model,
                        X_train=X_tr,
                        y_train=y_tr,
                        device=device,
                        val_ratio=0.25,
                        lr=cfg["lr"],
                        weight_decay=cfg["weight_decay"],
                        batch_size=cfg["batch_size"],
                        max_epochs=cfg["max_epochs"],
                        patience=cfg["patience"],
                        seed=seed + fold,
                    )
                    yp, ypr = predict_nn(model, X_te, device=device)

                oof_true.append(y_te)
                oof_pred.append(yp)
                oof_prob.append(ypr)

            y_true_all = np.concatenate(oof_true)
            y_pred_all = np.concatenate(oof_pred)
            y_prob_all = np.concatenate(oof_prob)
            m = compute_metrics(y_true_all, y_pred_all, y_prob_all)

            rows.append(
                {
                    "dataset": "stroke_liu2024",
                    "protocol": f"transfer_fewshot_{n_splits}fold",
                    "n_channels": n_chans,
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
    out_path = RESULTS_DIR / "exp3_transfer_fewshot.csv"
    df.to_csv(out_path, index=False)
    print_summary_table(df, f"Few-Shot Transfer Summary (elapsed {time.time() - t_start:.1f}s)")
    print(f"Saved: {out_path}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3: Healthy -> Acute Stroke Transfer Learning")
    parser.add_argument("--only", choices=["all", "pretrain", "zeroshot", "fewshot"], default="all")
    parser.add_argument("--force-pretrain", action="store_true", help="Re-train PhysioNet checkpoints even if cached")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    riem_bundle = pretrain_on_physionet(seed=args.seed, force=args.force_pretrain)

    if args.only in ("all", "zeroshot"):
        run_zero_shot_transfer(riem_bundle)
    if args.only in ("all", "fewshot"):
        run_few_shot_transfer(riem_bundle, seed=args.seed)


if __name__ == "__main__":
    main()
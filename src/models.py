from __future__ import annotations
import torch.nn as nn
from braindecode.models import EEGConformer, EEGNet, ShallowFBCSPNet
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = ("RiemannianTS", "EEGNet", "ShallowConvNet", "EEGConformer")


def build_riemannian_model(seed: int = 42) -> Pipeline:
    """Build the Riemannian Geometry baseline (OAS covariance + Tangent Space + LogReg)."""
    return Pipeline(
        [
            ("cov", Covariances(estimator="oas")),
            ("ts", TangentSpace(metric="riemann")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
        ]
    )


def build_nn_model(
    model_name: str,
    n_chans: int,
    n_times: int,
    n_outputs: int = 2,
    drop_prob: float | None = None,
) -> nn.Module:
    """Instantiate a Braindecode neural architecture configured for 128 Hz MI-EEG."""
    if model_name == "EEGNet":
        return EEGNet(
            n_chans=n_chans,
            n_outputs=n_outputs,
            n_times=n_times,
            F1=8,
            D=2,
            F2=16,
            kernel_length=64,
            batch_norm_momentum=0.1,
            drop_prob=0.25 if drop_prob is None else drop_prob,
        )

    if model_name == "ShallowConvNet":
        return ShallowFBCSPNet(
            n_chans=n_chans,
            n_outputs=n_outputs,
            n_times=n_times,
            n_filters_time=40,
            filter_time_length=25,
            n_filters_spat=40,
            pool_time_length=75,
            pool_time_stride=15,
            drop_prob=0.5 if drop_prob is None else drop_prob,
        )

    if model_name == "EEGConformer":
        dp = 0.5 if drop_prob is None else drop_prob
        return EEGConformer(
            n_chans=n_chans,
            n_outputs=n_outputs,
            n_times=n_times,
            n_filters_time=40,
            filter_time_length=25,
            pool_time_length=75,
            pool_time_stride=15,
            num_layers=6,
            num_heads=10,
            drop_prob=dp,
            att_drop_prob=dp,
        )

    raise ValueError(f"Unknown neural model: {model_name}. Expected one of {MODEL_NAMES[1:]}.")


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
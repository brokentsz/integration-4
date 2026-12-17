"""Descriptive statistics computed once at training time (R2.9)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .model import CATEGORICAL, NUMERIC, TARGET  # noqa: E402


def _r(x) -> float | None:
    return None if pd.isna(x) else round(float(x), 4)


def compute_stats(df: pd.DataFrame) -> dict:
    target = df[TARGET]
    log_target = np.log1p(target)
    stats = {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "missing_fraction": {c: _r(df[c].isna().mean()) for c in df.columns},
        "numeric": {
            c: {k: _r(v) for k, v in df[c].describe().items()} | {"skew": _r(df[c].skew())}
            for c in NUMERIC
        },
        "categorical": {
            c: {
                "n_unique": int(df[c].nunique()),
                "frequencies": {str(k): int(v) for k, v in df[c].value_counts().items()},
            }
            for c in CATEGORICAL
        },
        "target": {
            "name": TARGET,
            "transformation": "log1p (inside TransformedTargetRegressor)",
            "describe": {k: _r(v) for k, v in target.describe().items()},
            "skew_before": _r(target.skew()),
            "skew_after_log1p": _r(log_target.skew()),
        },
    }
    return stats


def target_figure(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(df[TARGET], bins=50, color="#4C72B0")
    axes[0].set_title(f"SalePrice (skew = {df[TARGET].skew():.2f})")
    axes[0].set_xlabel("USD")
    axes[1].hist(np.log1p(df[TARGET]), bins=50, color="#55A868")
    axes[1].set_title(f"log1p(SalePrice) (skew = {np.log1p(df[TARGET]).skew():.2f})")
    axes[1].set_xlabel("log1p(USD)")
    for ax in axes:
        ax.set_ylabel("count")
    fig.tight_layout()
    return fig

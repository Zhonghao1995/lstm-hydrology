"""Optional target transforms for skewed discharge.

Discharge is right-skewed — many low-flow days, a few big peaks. Modelling
log/sqrt flow stops the network from hedging toward the mean and shaving the
peaks. Each entry is ``(forward, inverse)``; the inverse also clips predictions
to non-negative flow. Shared by the training and prediction scripts.
"""
import numpy as np

TRANSFORMS = {
    "none": (lambda x: x, lambda x: np.clip(x, 0.0, None)),
    "sqrt": (np.sqrt, lambda x: np.clip(x, 0.0, None) ** 2),
    "log": (np.log1p, lambda x: np.expm1(np.clip(x, 0.0, None))),
}

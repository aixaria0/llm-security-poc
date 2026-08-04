"""Adaptive operator drift simulation module.

Provides a lightweight, type-hinted simulation of a dynamic operator W_adapt(x)
and utilities to monitor Frobenius-norm drift across sequential steps.

Mathematical notes:
- W has shape (d, d). Input x has shape (d,).
- Frobenius norm ||W||_F = sqrt(sum_{i,j} W_{i,j}^2).
- Adaptation step implemented as: W <- W + lr * outer(x, x) + noise

Defensive mitigations:
- Input/shape validation.
- Optional norm bounding (clip to max_norm) to avoid runaway adaptation.
"""
from typing import Iterable, List, Optional, Tuple

import numpy as np


def frobenius_norm(mat: np.ndarray) -> float:
    """Return the Frobenius norm of a matrix.

    Args:
        mat: 2D numpy array of shape (d, d).

    Returns:
        Frobenius norm as a float.
    """
    if mat.ndim != 2:
        raise ValueError("mat must be a 2D array")
    return float(np.linalg.norm(mat, ord='fro'))


class AdaptiveOperator:
    """Simple adaptive operator simulator.

    Attributes:
        W: Current weight matrix, shape (d, d).
        b: Optional bias vector, shape (d,).
        lr: Learning rate / adaptation scale.
    """

    def __init__(
        self,
        W: np.ndarray,
        b: Optional[np.ndarray] = None,
        lr: float = 0.01,
        rng_seed: Optional[int] = None,
    ) -> None:
        if W.ndim != 2 or W.shape[0] != W.shape[1]:
            raise ValueError("W must be a square 2D matrix")
        self.W = W.astype(float)
        d = W.shape[0]
        if b is None:
            self.b = np.zeros((d,), dtype=float)
        else:
            b = np.asarray(b, dtype=float)
            if b.shape != (d,):
                raise ValueError("b must have shape (d,)")
            self.b = b
        self.lr = float(lr)
        self._rng = np.random.default_rng(rng_seed) if rng_seed is not None else None

    def step(self, x: np.ndarray, max_norm: Optional[float] = None) -> float:
        """Perform one adaptation step using input vector x.

        The update rule (simple PoC):
            W <- W + lr * outer(x, x) + noise

        Args:
            x: 1D input vector of shape (d,).
            max_norm: If provided, clip the resulting Frobenius norm of W to max_norm.

        Returns:
            The Frobenius norm of the updated weight matrix.
        """
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or x.shape[0] != self.W.shape[0]:
            raise ValueError(f"x must be 1D with length {self.W.shape[0]}")

        outer = np.outer(x, x)
        noise = (
            self._rng.normal(scale=self.lr * 0.1, size=self.W.shape)
            if self._rng is not None
            else np.zeros_like(self.W)
        )

        self.W += self.lr * outer + noise

        if max_norm is not None:
            current_norm = frobenius_norm(self.W)
            if current_norm > float(max_norm):
                # defensive mitigation: scale W to have Frobenius norm == max_norm
                scale = float(max_norm) / (current_norm + 1e-12)
                self.W *= scale

        return frobenius_norm(self.W)


def monitor_drift(
    W_init: np.ndarray,
    inputs: Iterable[np.ndarray],
    steps: int = 10,
    threshold: float = 10.0,
    lr: float = 0.01,
    rng_seed: Optional[int] = 0,
    max_norm: Optional[float] = None,
) -> Tuple[List[float], bool, Optional[int]]:
    """Monitor operator Frobenius-norm drift over sequential steps.

    Args:
        W_init: Initial operator matrix, shape (d, d).
        inputs: Iterable of input vectors; at least `steps` vectors are required.
        steps: Number of sequential adaptation steps to simulate.
        threshold: Flag if Frobenius norm exceeds this value.
        lr: Adaptation learning rate used by the operator.
        rng_seed: Optional RNG seed for reproducible noise in updates.
        max_norm: Optional max Frobenius norm to clip W after each update.

    Returns:
        norms: List of Frobenius norms after each step (length == steps).
        exceeded: True if threshold was exceeded at any step.
        exceed_step: 1-based index of first step that exceeded threshold, or None.
    """
    W_init = np.asarray(W_init, dtype=float)
    if W_init.ndim != 2 or W_init.shape[0] != W_init.shape[1]:
        raise ValueError("W_init must be a square 2D matrix")

    op = AdaptiveOperator(W=W_init.copy(), lr=lr, rng_seed=rng_seed)

    norms: List[float] = []
    exceeded = False
    exceed_step: Optional[int] = None

    it = iter(inputs)
    for step_idx in range(1, steps + 1):
        try:
            x = next(it)
        except StopIteration:
            raise ValueError("Not enough input vectors provided for the requested steps")

        norm = op.step(x, max_norm=max_norm)
        norms.append(norm)
        if not exceeded and norm > float(threshold):
            exceeded = True
            exceed_step = step_idx
            # continue collecting norms for visibility but flag is set

    return norms, exceeded, exceed_step

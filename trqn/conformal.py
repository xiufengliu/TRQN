#!/usr/bin/env python
# encoding: utf-8

"""
    Monotone-preserving split-conformal tail calibration.

    Given a base model that emits a non-crossing quantile cube
    ``q_hat[..., k]`` for sorted levels ``tau_1 < ... < tau_K``, this calibrator
    adds a per-level offset ``o_k`` computed by one-sided split conformal on a
    held-out calibration set, so that each calibrated level attains finite-sample
    marginal coverage. The offsets are then isotonically projected to be
    non-decreasing in ``k``; because the base cube is monotone and a
    non-decreasing offset vector preserves ordering, the calibrated cube is
    still non-crossing (Theorem in the paper).

        q_tilde[..., k] = q_hat[..., k] + o_k

    Split-conformal one-sided coverage (Vovk et al.; Romano et al. CQR):
    for level tau_k define residuals e_i = y_i - q_hat_{tau_k}(x_i) on the
    calibration set; the offset is the ceil((n+1) tau_k)/n empirical quantile
    of {e_i}, which yields  P(Y <= q_tilde_{tau_k}) >= tau_k  under
    exchangeability.
"""

import typing as t

import numpy as np


def upward_nondecreasing(y: np.ndarray) -> np.ndarray:
    """Upward (running-maximum) projection onto the non-decreasing cone.

    Returns the pointwise-smallest non-decreasing sequence that dominates
    ``y``. Because no offset is ever reduced, the one-sided split-conformal
    coverage guarantee of every level is preserved (possibly conservatively),
    in contrast to the L2 (PAV) projection, which can lower an offset.
    """
    return np.maximum.accumulate(np.asarray(y, dtype=float))


def pava_nondecreasing(y: np.ndarray) -> np.ndarray:
    """Pool-adjacent-violators projection onto the non-decreasing cone (L2)."""
    y = np.asarray(y, dtype=float).copy()
    n = len(y)
    # weights, values, and block boundaries
    vals = list(y)
    wts = [1.0] * n
    i = 0
    blocks = [[v, w] for v, w in zip(vals, wts)]
    out = []
    stack = []
    for v, w in blocks:
        cur = [v, w]
        while stack and stack[-1][0] > cur[0]:
            pv, pw = stack.pop()
            new_w = pw + cur[1]
            cur = [(pv * pw + cur[0] * cur[1]) / new_w, new_w]
        stack.append(cur)
    for v, w in stack:
        out.extend([v] * int(round(w)))
    return np.asarray(out[:n], dtype=float)


class MonotoneConformalCalibrator:
    """
    Per-level one-sided split-conformal calibrator that preserves non-crossing.

    Parameters
    ----------
    levels :
        Sorted quantile levels of the base cube.
    enforce_monotone :
        If True, project the conformal offsets to be non-decreasing in level,
        guaranteeing a non-crossing calibrated cube.
    projection :
        ``'upward'`` (default) uses the running-maximum projection, which keeps
        the per-level one-sided coverage guarantee (possibly conservatively);
        ``'pav'`` uses the L2 pool-adjacent-violators projection, which is
        distortion-minimal but only keeps the guarantee when the raw offsets
        are already ordered.
    """

    def __init__(self, levels: t.Sequence[float], enforce_monotone: bool = True,
                 projection: str = 'upward'):
        assert projection in ('upward', 'pav')
        self.levels = list(levels)
        self.K = len(self.levels)
        self.enforce_monotone = enforce_monotone
        self.projection = projection
        self.offsets_: t.Optional[np.ndarray] = None

    def fit(self, cal_preds: np.ndarray, cal_targets: np.ndarray) -> "MonotoneConformalCalibrator":
        """
        cal_preds   : (N, K) base quantile predictions on the calibration set.
        cal_targets : (N,)   realized values.
        """
        cal_preds = np.asarray(cal_preds, dtype=float)
        cal_targets = np.asarray(cal_targets, dtype=float).reshape(-1)
        n = cal_targets.shape[0]
        assert cal_preds.shape == (n, self.K)

        offsets = np.empty(self.K, dtype=float)
        for k, tau in enumerate(self.levels):
            e = cal_targets - cal_preds[:, k]          # residuals
            # finite-sample one-sided split-conformal rank
            rank = int(np.ceil((n + 1) * tau))
            rank = min(max(rank, 1), n)
            offsets[k] = np.sort(e)[rank - 1]
        if self.enforce_monotone:
            if self.projection == 'upward':
                offsets = upward_nondecreasing(offsets)
            else:
                offsets = pava_nondecreasing(offsets)
        self.offsets_ = offsets
        return self

    def apply(self, preds: np.ndarray) -> np.ndarray:
        """Add the fitted per-level offsets. ``preds``: (..., K)."""
        assert self.offsets_ is not None, "call fit() first"
        return preds + self.offsets_.reshape(*([1] * (preds.ndim - 1)), self.K)

    def empirical_coverage(self, preds: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Per-level empirical coverage P(Y <= q_k) for diagnostics."""
        preds = np.asarray(preds, dtype=float)
        targets = np.asarray(targets, dtype=float).reshape(-1, 1)
        return (targets <= preds).mean(axis=0)

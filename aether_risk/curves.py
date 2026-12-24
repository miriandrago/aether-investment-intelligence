"""Model-independent, weighted energy shortfall calculations.

These functions consume a signed generation distribution supplied by the
caller. They neither forecast generation nor make contract decisions.
"""
from dataclasses import dataclass

import numpy as np

from ._projection import reconcile, support_from_training


def _vector(value, name):
    result = np.asarray(value, dtype=float)
    if result.ndim != 1 or not result.size or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite one-dimensional array")
    return result


@dataclass(frozen=True)
class ShortfallCurve:
    """One marginal risk curve. Each value aligns with commitments_mw."""

    commitments_mw: tuple[float, ...]
    probability_shortfall: tuple[float, ...]
    expected_shortfall_mwh: tuple[float, ...]


def shortfall_curve(generation_mw, commitments_mw, *, weights=None,
                    duration_hours=0.5) -> ShortfallCurve:
    """Compute P(G < C) and E[max(C-G, 0)] × duration in MWh.

    Generation may be signed (e.g. net metered generation). Commitments must
    be nonnegative and strictly increasing. Weights are nonnegative relative
    scenario probabilities; omitted weights are equal. A generation exactly
    equal to the commitment does not trigger a shortfall.
    """
    g = _vector(generation_mw, "generation_mw")
    c = _vector(commitments_mw, "commitments_mw")
    if np.any(c < 0) or np.any(np.diff(c) <= 0):
        raise ValueError("Commitments must be nonnegative and strictly increasing")
    if isinstance(duration_hours, (bool, np.bool_)) or not np.isscalar(duration_hours):
        raise ValueError("duration_hours must be a positive finite number")
    duration = float(duration_hours)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration_hours must be a positive finite number")
    w = np.ones(g.size) if weights is None else _vector(weights, "weights")
    if w.shape != g.shape or np.any(w < 0) or not np.any(w > 0):
        raise ValueError("Weights must align with generation and have positive mass")
    # Normalize safely even for very large positive relative weights.
    w = w / w.max()
    w = w / w.sum()
    probs, deficits = [], []
    for commitment in c:
        gap = commitment - g
        probs.append(float(np.clip(w[gap > 0].sum(), 0, 1)))
        deficits.append(float(np.dot(w, np.maximum(gap, 0)) * duration))
    if not np.isfinite(deficits).all():
        raise ValueError("Shortfall calculation overflowed")
    return ShortfallCurve(tuple(map(float, c)), tuple(probs), tuple(deficits))


@dataclass(frozen=True)
class ReconciledRisk:
    """Finite-support projection of one set of normalized risk moments."""

    support: tuple[float, ...]
    weights: tuple[float, ...]
    thresholds: tuple[float, ...]
    probability_shortfall: tuple[float, ...]
    normalized_expected_shortfall: tuple[float, ...]
    mean_squared_moment_error: float


def reconcile_risk(thresholds, probability, expected_deficit, *, support,
                   iterations=200) -> ReconciledRisk:
    """Project contradictory estimates onto a coherent marginal distribution.

    All generation, thresholds and expected deficits must be normalized by
    the same positive capacity. The support should originate from training
    observations or a justified physical scenario model. The equal-weight
    squared-error projection is approximate: it is not a calibration proof,
    a tail guarantee, or a joint portfolio model.
    """
    t = _vector(thresholds, "thresholds")
    p = _vector(probability, "probability")
    s = _vector(expected_deficit, "expected_deficit")
    x = _vector(support, "support")
    if len(t) != len(p) or len(p) != len(s):
        raise ValueError("All moment vectors must have the same length")
    if np.any(np.diff(x) <= 0):
        raise ValueError("Support must be strictly increasing")
    if isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, (int, np.integer)) or not 1 <= iterations <= 10_000:
        raise ValueError("iterations must be an integer between 1 and 10000")
    pp, ss, w = reconcile(p[None, :], s[None, :], x, t, iterations=int(iterations))
    # Report exact properties of the resulting distribution, only rounding
    # floating-point probability boundary noise.
    pp = np.clip(pp[0], 0, 1)
    ss = ss[0]
    error = float(np.mean(np.square(pp - p) + np.square(ss - s)))
    if not np.isfinite(error) or not np.isfinite(w).all() or not np.isclose(w.sum(), 1, atol=1e-10):
        raise ValueError("Projection produced invalid moments")
    return ReconciledRisk(tuple(map(float, x)), tuple(map(float, w[0])),
                          tuple(map(float, t)), tuple(map(float, pp)),
                          tuple(map(float, ss)), error)

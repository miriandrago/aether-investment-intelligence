"""Aether's open-source marginal energy risk library."""
from .curves import ReconciledRisk, ShortfallCurve, reconcile_risk, shortfall_curve
from ._projection import support_from_training

__version__ = "0.1.0"
__all__ = [
    "ReconciledRisk", "ShortfallCurve", "reconcile_risk", "shortfall_curve",
    "support_from_training", "__version__",
]

"""Reproducible offline example (synthetic scenarios; no API keys)."""
from dataclasses import asdict
import json
from aether_risk import reconcile_risk, shortfall_curve

curve = shortfall_curve([20, 50, 80], [25, 50, 75],
                        weights=[0.2, 0.5, 0.3])
assert abs(curve.expected_shortfall_mwh[1] - 3.0) < 1e-10
print(json.dumps(asdict(curve), indent=2))

# Independent model estimates may contradict each other. Project them onto
# a common normalized generation support to restore marginal coherence.
result = reconcile_risk([0.25, 0.5, 0.75], [0.55, 0.35, 0.80],
                        [0.10, 0.05, 0.28], support=[0, .25, .5, .75, 1])
assert all(a <= b + 1e-12 for a, b in zip(result.probability_shortfall,
                                          result.probability_shortfall[1:]))
print(json.dumps(asdict(result), indent=2))

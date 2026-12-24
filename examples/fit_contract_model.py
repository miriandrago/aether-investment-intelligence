"""Train the experimental ML model on deterministic synthetic data."""
import json
import numpy as np
import pandas as pd
from aether_risk.contract_model import ContractRiskModel

rng = np.random.default_rng(42)

def sample(date, rows=240):
    forecast = rng.uniform(0, 100, rows)
    actual = np.clip(forecast + rng.normal(0, 12, rows), 0, 100)
    return pd.DataFrame({"date": date, "actual": actual, "forecast": forecast,
                         "capacity": 100., "period": 13, "issue_lead_h": 20.})

if __name__ == "__main__":
    model = ContractRiskModel().fit(sample("2025-01-01"), sample("2025-02-01"))
    inputs = pd.DataFrame({"forecast": [45.], "capacity": [100.],
                           "period": [13], "issue_lead_h": [20.]})
    print(json.dumps(model.predict_curve(inputs), indent=2))

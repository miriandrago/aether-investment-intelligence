"""Experimental lead-independent risk inference.

The constant is an internal feature-ablation control, not a timestamp.
This interface does not authorize use with an unvalidated forecast product.
"""
import numpy as np
import pandas as pd
from prospective_risk_models import PairedRiskModels
from prospective_risk_panel import LEVELS
from uk_sdk_lead_ablation import ABLATION_CONSTANT,remove_lead

INPUTS=("forecast","capacity","period")

class LeadIndependentRiskModels:
    def __init__(self):
        self._paired=None

    def fit(self,train,cal):
        self._paired=PairedRiskModels().fit(remove_lead(train),remove_lead(cal))
        return self

    def predict(self,frame,level):
        if self._paired is None:raise ValueError("Fit models before prediction")
        if not isinstance(frame,pd.DataFrame) or not frame.columns.is_unique or set(frame.columns)!=set(INPUTS):
            raise ValueError("Require only forecast, capacity and period")
        if level not in LEVELS:raise ValueError("Unsupported commitment level")
        f=frame.loc[:,list(INPUTS)].copy()
        f["issue_lead_h"]=ABLATION_CONSTANT
        result=self._paired.predict(f,level)
        return {**result,"status":"experimental_lead_independent",
                "issue_timestamp_required":False,
                "limitations":["Lead feature removed through constant ablation; no issue timestamp inferred.",
                 "Retrospective evidence only; current forecast product portability not established.",
                 "No financial loss, operational readiness or production authorization claim."]}

    def predict_capture(self,record,level):
        """Accept forecast values only, not fabricated issue timestamps.

        Receipt evidence, product identity and cutoff validation belong to
        the prospective collector; this does not seal or score a pilot case.
        """
        if not isinstance(record,dict) or set(record)!={"forecast_mw","capacity_mw","period"}:
            raise ValueError("Require forecast_mw, capacity_mw and period")
        frame=pd.DataFrame([{"forecast":record["forecast_mw"],"capacity":record["capacity_mw"],"period":record["period"]}])
        return self.predict(frame,level)

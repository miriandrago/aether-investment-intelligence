"""Shared feature schema and normalized risk targets."""
import numpy as np

THRESHOLDS=(.25,.5,.75)
FEATURES=["ratio","logcap","period","issue_lead_h"]

def targets(actual,capacity,threshold):
    a,c=np.asarray(actual,float),np.asarray(capacity,float)
    if a.shape!=c.shape or a.ndim!=1 or not len(a) or not np.isfinite(a).all() or not np.isfinite(c).all() or np.any(c<=0) or not 0<threshold<=1:
        raise ValueError("Invalid fixed position")
    deficit=np.maximum(threshold-a/c,0)
    return (deficit>0).astype(int),deficit

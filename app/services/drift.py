"""Calcul réel du PSI (Population Stability Index) par variable."""
import numpy as np
import pandas as pd

EPS = 1e-6


def psi(reference: pd.Series, production: pd.Series, bins: int = 10) -> float:
    ref = reference.dropna().astype(float).to_numpy()
    prod = production.dropna().astype(float).to_numpy()
    if ref.size == 0 or prod.size == 0:
        return 0.0
    uniq = np.unique(ref)
    if uniq.size <= bins:  # variable discrète : une classe par valeur
        cats = np.union1d(uniq, np.unique(prod))
        r = np.array([(ref == c).mean() for c in cats])
        p = np.array([(prod == c).mean() for c in cats])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / ref.size
        p = np.histogram(prod, edges)[0] / prod.size
    r, p = np.clip(r, EPS, None), np.clip(p, EPS, None)
    return float(np.sum((p - r) * np.log(p / r)))


def compute_drift(ref: pd.DataFrame, prod: pd.DataFrame, threshold: float, ratio: float) -> dict:
    cols = [c for c in ref.columns if c in prod.columns and pd.api.types.is_numeric_dtype(ref[c])]
    per = {c: psi(ref[c], prod[c]) for c in cols}
    drifted = [c for c, v in per.items() if v >= threshold]
    mean_psi = float(np.mean(list(per.values()))) if per else 0.0
    return {
        "per_feature": per,
        "drifted": drifted,
        "psi_score": mean_psi,
        "total": len(cols),
        "drift_detected": bool(cols) and len(drifted) / len(cols) >= ratio,
    }

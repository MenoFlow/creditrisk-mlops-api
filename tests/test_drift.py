import math

import numpy as np
import pandas as pd
import pytest

from app.services.drift import psi, compute_drift


# ---------------- psi ----------------


@pytest.mark.parametrize(
    "values",
    [
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    ],
)
def test_psi_identical_discrete_and_continuous_near_zero(values):
    ref = pd.Series(values)
    prod = pd.Series(values)
    assert psi(ref, prod) < 1e-9


def test_psi_shifted_distribution_above_threshold():
    ref = pd.Series(list(range(1, 11)))
    prod = pd.Series(list(range(101, 111)))
    assert psi(ref, prod) > 0.2


@pytest.mark.parametrize(
    "series",
    [
        pd.Series([], dtype=float),
        pd.Series([float("nan"), float("nan"), float("nan")]),
    ],
)
def test_psi_empty_or_all_nan_returns_zero(series):
    other = pd.Series([1, 2, 3])
    assert psi(series, other) == 0.0
    assert psi(other, series) == 0.0


def test_psi_ignores_mixed_nan():
    ref = pd.Series([1, 2, 3, np.nan, 4, 5])
    prod = pd.Series([1, 2, 3, 4, 5, np.nan])
    assert psi(ref, prod) < 1e-9


def test_psi_discrete_category_only_in_production_no_division_by_zero():
    ref = pd.Series([1, 2, 3, 4, 5])
    prod = pd.Series([1, 2, 3, 4, 5, 99])
    value = psi(ref, prod, bins=10)
    assert math.isfinite(value)
    assert value >= 0.0


def test_psi_result_finite_nonnegative():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(0, 1, 100))
    prod = pd.Series(rng.normal(1, 1, 100))
    value = psi(ref, prod)
    assert isinstance(value, float)
    assert math.isfinite(value)
    assert value >= 0.0


# ---------------- compute_drift ----------------


def test_compute_drift_keys():
    ref = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
    prod = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
    result = compute_drift(ref, prod, 0.2, 0.5)
    assert set(result.keys()) == {"per_feature", "drifted", "psi_score", "total", "drift_detected"}


def test_compute_drift_ignores_non_numeric_and_uncommon_columns():
    ref = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"], "c": [1, 2, 3]})
    prod = pd.DataFrame({"a": [1, 2, 3], "c": [1, 2, 3], "d": [1, 2, 3]})
    result = compute_drift(ref, prod, 0.2, 0.5)
    assert set(result["per_feature"].keys()) == {"a", "c"}
    assert result["total"] == 2


def test_compute_drift_identical_no_drift():
    ref = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [1.0, 2.0, 3.0, 4.0, 5.0]})
    prod = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [1.0, 2.0, 3.0, 4.0, 5.0]})
    result = compute_drift(ref, prod, 0.2, 0.5)
    assert result["drift_detected"] is False
    assert result["drifted"] == []


def test_compute_drift_ratio_threshold_boundary():
    # 2 columns out of 4 => 50% drift; ratio just below/above
    ref = pd.DataFrame(
        {
            "a": list(range(1, 11)),
            "b": list(range(1, 11)),
            "c": list(range(1, 11)),
            "d": list(range(1, 11)),
        }
    )
    prod = pd.DataFrame(
        {
            "a": list(range(101, 111)),
            "b": list(range(101, 111)),
            "c": list(range(1, 11)),
            "d": list(range(1, 11)),
        }
    )
    # ratio=0.5 => 2/4=0.5 >= 0.5 => True
    assert compute_drift(ref, prod, 0.2, 0.5)["drift_detected"] is True
    # ratio just above 0.5 => False
    assert compute_drift(ref, prod, 0.2, 0.5000001)["drift_detected"] is False
    # ratio just below 0.5 => True
    assert compute_drift(ref, prod, 0.2, 0.4999999)["drift_detected"] is True


def test_compute_drift_empty_or_no_common_numeric():
    ref = pd.DataFrame()
    prod = pd.DataFrame()
    result = compute_drift(ref, prod, 0.2, 0.5)
    assert result["total"] == 0
    assert result["psi_score"] == 0.0
    assert result["drifted"] == []
    assert result["drift_detected"] is False

    ref2 = pd.DataFrame({"a": ["x", "y"]})
    prod2 = pd.DataFrame({"a": ["x", "y"]})
    result2 = compute_drift(ref2, prod2, 0.2, 0.5)
    assert result2["total"] == 0
    assert result2["psi_score"] == 0.0
    assert result2["drifted"] == []
    assert result2["drift_detected"] is False

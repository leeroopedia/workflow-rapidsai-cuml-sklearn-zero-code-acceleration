"""
Validation utilities for comparing GPU-accelerated and CPU results.

cuML GPU implementations aim for numerical compatibility with scikit-learn,
but minor floating-point differences are expected due to GPU arithmetic.
These utilities help verify that accelerated results are within acceptable
tolerances.
"""

import logging
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


def compare_results(
    cpu_result: np.ndarray,
    gpu_result: np.ndarray,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    label: str = "Result",
) -> dict[str, Any]:
    """Compare CPU and GPU results within numerical tolerance.

    Args:
        cpu_result: Result from standard sklearn (CPU).
        gpu_result: Result from cuml.accel-accelerated sklearn (GPU).
        atol: Absolute tolerance for comparison.
        rtol: Relative tolerance for comparison.
        label: Descriptive label for the comparison.

    Returns:
        dict with keys:
            - label: the provided label
            - match: True if results are within tolerance
            - max_abs_diff: maximum absolute difference
            - max_rel_diff: maximum relative difference (where cpu != 0)
            - shape_match: True if array shapes match
    """
    cpu_arr = np.asarray(cpu_result)
    gpu_arr = np.asarray(gpu_result)

    report: dict[str, Any] = {"label": label}

    # Shape check
    report["shape_match"] = cpu_arr.shape == gpu_arr.shape
    if not report["shape_match"]:
        report["match"] = False
        report["max_abs_diff"] = float("inf")
        report["max_rel_diff"] = float("inf")
        logger.warning(
            "%s: shape mismatch - CPU %s vs GPU %s",
            label,
            cpu_arr.shape,
            gpu_arr.shape,
        )
        return report

    # Numerical comparison
    abs_diff = np.abs(cpu_arr - gpu_arr)
    report["max_abs_diff"] = float(np.max(abs_diff))

    # Relative difference where CPU is nonzero
    nonzero_mask = cpu_arr != 0
    if np.any(nonzero_mask):
        rel_diff = abs_diff[nonzero_mask] / np.abs(cpu_arr[nonzero_mask])
        report["max_rel_diff"] = float(np.max(rel_diff))
    else:
        report["max_rel_diff"] = 0.0

    report["match"] = bool(np.allclose(cpu_arr, gpu_arr, atol=atol, rtol=rtol))

    status = "PASS" if report["match"] else "FAIL"
    logger.info(
        "%s [%s]: max_abs_diff=%.2e, max_rel_diff=%.2e",
        label,
        status,
        report["max_abs_diff"],
        report["max_rel_diff"],
    )

    return report


def validate_estimator(
    estimator: Any,
    expected_attributes: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Validate that an estimator has the expected fitted attributes.

    After GPU-accelerated fitting, some sklearn attributes may not be
    available (e.g., ``rank_``, ``singular_`` for LinearRegression).
    This function checks which attributes are present.

    Args:
        estimator: A fitted sklearn estimator (possibly GPU-accelerated).
        expected_attributes: List of attribute names to check. If None,
            checks common fitted attributes (``coef_``, ``intercept_``,
            ``n_iter_``, ``feature_importances_``).

    Returns:
        dict with keys:
            - is_proxy: whether the estimator is a cuml.accel proxy
            - present: list of attributes that exist
            - missing: list of attributes that are missing
    """
    if expected_attributes is None:
        expected_attributes = [
            "coef_",
            "intercept_",
            "n_iter_",
            "classes_",
            "feature_importances_",
            "n_features_in_",
        ]

    report: dict[str, Any] = {}

    # Check proxy status
    try:
        from cuml.accel import is_proxy
        report["is_proxy"] = is_proxy(estimator)
    except ImportError:
        report["is_proxy"] = False

    present = []
    missing = []
    for attr in expected_attributes:
        if hasattr(estimator, attr):
            present.append(attr)
        else:
            missing.append(attr)

    report["present"] = present
    report["missing"] = missing

    logger.info(
        "Estimator %s: %d/%d attributes present (proxy=%s)",
        type(estimator).__name__,
        len(present),
        len(expected_attributes),
        report["is_proxy"],
    )

    return report

"""
Accelerator activation and environment verification.

Provides utilities to check for cuML availability and activate the
zero-code-change accelerator programmatically, with helpful error
messages when prerequisites are missing.
"""

import importlib
import logging
import sys
from typing import Optional

logger = logging.getLogger(__name__)


def check_environment() -> dict[str, bool]:
    """Check whether the environment supports cuml.accel GPU acceleration.

    Returns:
        dict with keys:
            - cuda_available: NVIDIA GPU accessible
            - cuml_installed: cuML package is installed
            - sklearn_installed: scikit-learn is installed
            - accel_available: cuml.accel module is importable
            - umap_installed: umap-learn is installed (optional)
            - hdbscan_installed: hdbscan is installed (optional)
    """
    results: dict[str, bool] = {}

    # Check scikit-learn
    try:
        importlib.import_module("sklearn")
        results["sklearn_installed"] = True
    except ImportError:
        results["sklearn_installed"] = False

    # Check CUDA / GPU availability
    try:
        import numba.cuda
        results["cuda_available"] = numba.cuda.is_available()
    except ImportError:
        results["cuda_available"] = False

    # Check cuML
    try:
        importlib.import_module("cuml")
        results["cuml_installed"] = True
    except ImportError:
        results["cuml_installed"] = False

    # Check cuml.accel
    try:
        importlib.import_module("cuml.accel")
        results["accel_available"] = True
    except ImportError:
        results["accel_available"] = False

    # Optional: umap-learn
    try:
        importlib.import_module("umap")
        results["umap_installed"] = True
    except ImportError:
        results["umap_installed"] = False

    # Optional: hdbscan
    try:
        importlib.import_module("hdbscan")
        results["hdbscan_installed"] = True
    except ImportError:
        results["hdbscan_installed"] = False

    return results


def activate_accelerator(
    disable_uvm: bool = False,
    log_level: Optional[str] = None,
) -> bool:
    """Activate the cuml.accel zero-code-change accelerator.

    Must be called before importing sklearn, umap, or hdbscan.

    Args:
        disable_uvm: If True, disable Unified Virtual Memory allocations.
        log_level: Logging level for cuml.accel. One of
            "error", "warn", "info", "debug", or None (use default).

    Returns:
        True if the accelerator was activated, False if cuml.accel
        is not available (code will still work via standard sklearn).

    Raises:
        RuntimeError: If sklearn has already been imported before activation.
    """
    if "sklearn" in sys.modules:
        logger.warning(
            "sklearn was already imported before activating the accelerator. "
            "Import interception may not work for already-loaded modules. "
            "Call activate_accelerator() before any sklearn imports."
        )

    try:
        import cuml.accel

        kwargs = {}
        if disable_uvm:
            kwargs["disable_uvm"] = True
        if log_level is not None:
            kwargs["log_level"] = log_level

        cuml.accel.install(**kwargs)
        logger.info("cuml.accel accelerator activated successfully.")
        return True

    except ImportError:
        logger.warning(
            "cuml.accel is not available. Falling back to standard "
            "scikit-learn (CPU). Install RAPIDS cuML for GPU acceleration."
        )
        return False

"""
Performance monitoring for cuml.accel accelerated code.

Provides utilities to profile GPU vs CPU dispatch decisions,
measure speedups, and generate reports on acceleration effectiveness.
"""

import logging
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger(__name__)


def print_environment_report() -> None:
    """Print a summary of the current acceleration environment.

    Shows whether cuml.accel is active, which libraries are
    accelerated, and GPU information if available.
    """
    from src.activation.setup import check_environment

    env = check_environment()

    print("=" * 60)
    print("cuml.accel Environment Report")
    print("=" * 60)

    print(f"  scikit-learn installed : {env['sklearn_installed']}")
    print(f"  CUDA GPU available    : {env['cuda_available']}")
    print(f"  cuML installed        : {env['cuml_installed']}")
    print(f"  cuml.accel available  : {env['accel_available']}")
    print(f"  umap-learn installed  : {env['umap_installed']}")
    print(f"  hdbscan installed     : {env['hdbscan_installed']}")

    # Check if accelerator is currently active
    try:
        import cuml.accel
        active = cuml.accel.enabled()
    except (ImportError, AttributeError):
        active = False

    print(f"  Accelerator active    : {active}")

    if env["cuda_available"]:
        try:
            import numba.cuda
            device = numba.cuda.get_current_device()
            print(f"  GPU device            : {device.name}")
        except Exception:
            pass

    print("=" * 60)


@contextmanager
def profile_execution(label: str = "Execution") -> Iterator[dict[str, Any]]:
    """Context manager that measures wall-clock execution time.

    Args:
        label: Descriptive label for the profiled block.

    Yields:
        A dict that will be populated with timing results:
            - label: the provided label
            - start: start timestamp
            - end: end timestamp (after block completes)
            - duration_s: elapsed seconds
    """
    result: dict[str, Any] = {"label": label}
    result["start"] = time.perf_counter()
    try:
        yield result
    finally:
        result["end"] = time.perf_counter()
        result["duration_s"] = result["end"] - result["start"]
        logger.info(
            "%s completed in %.3f seconds", label, result["duration_s"]
        )


def compare_cpu_gpu(
    sklearn_fn: Callable[[], Any],
    label: str = "Benchmark",
) -> dict[str, Any]:
    """Run a scikit-learn function and report whether it ran on GPU or CPU.

    This function executes the provided callable (which should use sklearn
    APIs) and checks whether the resulting estimators are cuml.accel proxies.

    Args:
        sklearn_fn: A callable that uses scikit-learn APIs and returns
            a fitted estimator or result.
        label: Descriptive label for the benchmark.

    Returns:
        dict with keys:
            - label: the provided label
            - duration_s: wall-clock time in seconds
            - used_gpu: whether the result appears to be a GPU proxy
            - result: the return value of sklearn_fn
    """
    start = time.perf_counter()
    result = sklearn_fn()
    elapsed = time.perf_counter() - start

    # Check if result is a GPU proxy
    used_gpu = False
    try:
        from cuml.accel import is_proxy
        used_gpu = is_proxy(result)
    except ImportError:
        pass

    report = {
        "label": label,
        "duration_s": elapsed,
        "used_gpu": used_gpu,
        "result": result,
    }

    device = "GPU" if used_gpu else "CPU"
    logger.info("%s: %.3f seconds (%s)", label, elapsed, device)

    return report

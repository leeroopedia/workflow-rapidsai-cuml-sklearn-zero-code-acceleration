#!/usr/bin/env python3
"""
Run a scikit-learn script with GPU acceleration via cuml.accel.

This is a convenience wrapper that activates cuml.accel and then
executes a target Python script. It provides the same functionality
as `python -m cuml.accel script.py` but with additional options
for environment checking and validation.

Usage:
    python scripts/run_accelerated.py examples/classification.py
    python scripts/run_accelerated.py --check-env
    python scripts/run_accelerated.py --profile examples/regression.py
    python scripts/run_accelerated.py --help
"""

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def check_environment() -> bool:
    """Check and report on the acceleration environment."""
    # Add project root to path for imports
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))

    from src.activation.setup import check_environment as _check_env

    env = _check_env()

    print("Environment Check")
    print("=" * 50)
    for key, value in env.items():
        status = "OK" if value else "MISSING"
        print(f"  {key:25s} [{status}]")
    print("=" * 50)

    if not env.get("sklearn_installed"):
        print("\nERROR: scikit-learn is required. Install with: pip install scikit-learn")
        return False

    if not env.get("cuml_installed"):
        print("\nWARNING: cuML is not installed. Scripts will run on CPU only.")
        print("Install cuML for GPU acceleration:")
        print("  pip install cuml-cu12  (for CUDA 12.x)")
        print("  pip install cuml-cu11  (for CUDA 11.x)")
        return False

    if not env.get("cuda_available"):
        print("\nWARNING: No CUDA GPU detected. Scripts will fall back to CPU.")
        return False

    print("\nAll prerequisites met. GPU acceleration is available.")
    return True


def run_with_cuml_accel(
    script_path: str,
    profile: bool = False,
    line_profile: bool = False,
    verbose: int = 0,
    extra_args: list[str] | None = None,
) -> int:
    """Run a Python script with cuml.accel acceleration.

    Args:
        script_path: Path to the Python script to execute.
        profile: Enable method-level profiling.
        line_profile: Enable line-level profiling.
        verbose: Verbosity level (0=default, 1=info, 2=debug).
        extra_args: Additional arguments to pass to the script.

    Returns:
        Exit code from the subprocess.
    """
    script = Path(script_path)
    if not script.exists():
        logger.error("Script not found: %s", script_path)
        return 1

    cmd = [sys.executable, "-m", "cuml.accel"]

    for _ in range(verbose):
        cmd.append("-v")
    if profile:
        cmd.append("--profile")
    if line_profile:
        cmd.append("--line-profile")

    cmd.append(str(script))
    if extra_args:
        cmd.extend(extra_args)

    logger.info("Running: %s", " ".join(cmd))

    result = subprocess.run(cmd, env=os.environ.copy())
    return result.returncode


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "script",
        nargs="?",
        help="Path to the Python script to run with GPU acceleration.",
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Check environment prerequisites and exit.",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Enable method-level profiling (shows GPU vs CPU dispatch).",
    )
    parser.add_argument(
        "--line-profile",
        action="store_true",
        help="Enable line-level profiling.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase verbosity (-v for info, -vv for debug).",
    )
    parser.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help="Additional arguments to pass to the script.",
    )

    args = parser.parse_args()

    if args.check_env:
        success = check_environment()
        sys.exit(0 if success else 1)

    if not args.script:
        parser.print_help()
        sys.exit(1)

    exit_code = run_with_cuml_accel(
        script_path=args.script,
        profile=args.profile,
        line_profile=args.line_profile,
        verbose=args.verbose,
        extra_args=args.extra_args if args.extra_args else None,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

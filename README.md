# Sklearn Zero-Code-Change GPU Acceleration

> GPU-accelerate existing scikit-learn code without modifying a single line, using RAPIDS cuML's zero-code-change accelerator.

## Overview

### What is this?

This workflow demonstrates how to use `cuml.accel` to transparently run existing scikit-learn Python code on NVIDIA GPUs. The accelerator intercepts sklearn imports at the Python level and replaces them with GPU-accelerated cuML equivalents. Your code stays exactly the same — you just change how you launch it.

### Why use this?

Rewriting scikit-learn code to use GPU libraries requires learning new APIs, changing imports, converting data formats, and handling device placement. `cuml.accel` eliminates all of that:

- **No code changes**: The same `.py` file runs on CPU or GPU
- **Automatic fallback**: If a GPU operation isn't supported, it silently falls back to the CPU sklearn implementation
- **Broad coverage**: Accelerates classifiers, regressors, clustering, decomposition, preprocessing, neighbors, and SVM estimators
- **Pipeline-safe**: Works with sklearn pipelines, cross-validation, and model selection

### When to use this?

- You have existing sklearn code and access to an NVIDIA GPU
- You want to speed up training/inference without rewriting code
- You're benchmarking CPU vs GPU performance for ML workloads
- You're running sklearn-based libraries (e.g., BERTopic) that you can't easily modify
- You want a single codebase that works on both GPU and CPU-only machines

**Example use cases:**
- Accelerating hyperparameter search across many sklearn estimators
- Speeding up batch inference in production pipelines
- Running large-scale clustering (KMeans, DBSCAN) on datasets that are slow on CPU
- Dropping GPU acceleration into CI/CD pipelines with no code changes

---

## Quick Start

### Prerequisites

- Python 3.10+
- scikit-learn >= 1.2
- NVIDIA GPU with CUDA drivers (for GPU acceleration)
- RAPIDS cuML (see installation below)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-rapidsai-cuml-sklearn-zero-code-acceleration.git
cd workflow-rapidsai-cuml-sklearn-zero-code-acceleration
pip install -r requirements.txt
```

To install cuML for GPU acceleration (choose your CUDA version):

```bash
# CUDA 12.x
pip install cuml-cu12

# CUDA 11.x
pip install cuml-cu11

# Or via conda
conda install -c rapidsai -c conda-forge -c nvidia cuml
```

### Basic Usage

```bash
# Run any sklearn script with GPU acceleration — no code changes needed:
python -m cuml.accel examples/classification.py

# Same script on CPU (standard sklearn):
python examples/classification.py

# With profiling to see GPU vs CPU dispatch:
python -m cuml.accel --profile examples/classification.py
```

---

## Project Structure

```
workflow-rapidsai-cuml-sklearn-zero-code-acceleration/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Default configuration parameters
├── src/
│   ├── __init__.py
│   ├── activation/
│   │   ├── __init__.py
│   │   └── setup.py            # Environment checks and accelerator activation
│   ├── profiling/
│   │   ├── __init__.py
│   │   └── monitor.py          # Timing, comparison, and reporting utilities
│   └── validation/
│       ├── __init__.py
│       └── compare.py          # Numerical comparison between CPU/GPU results
├── examples/
│   ├── classification.py       # Classification (LogisticRegression, RandomForest)
│   ├── clustering.py           # Clustering (KMeans, DBSCAN)
│   ├── regression.py           # Regression (Linear, Ridge, ElasticNet)
│   ├── dimensionality_reduction.py  # PCA and UMAP
│   └── programmatic_activation.py   # Activate cuml.accel from Python code
└── scripts/
    ├── run_accelerated.py      # Convenience wrapper with environment checks
    ├── benchmark.py            # Benchmark suite across multiple estimators
    └── validate_results.py     # Validate GPU vs CPU numerical consistency
```

**Why this structure?**

This is an acceleration/developer-tools workflow, not a model training project. The structure separates:
- **`src/`** — Reusable utilities for activation, profiling, and validation
- **`examples/`** — Self-contained sklearn scripts that work identically on CPU and GPU
- **`scripts/`** — Entry points for running, benchmarking, and validating the acceleration

The examples use only standard sklearn imports, demonstrating the "zero code change" principle. The `src/` utilities provide optional tooling on top.

---

## Configuration

### Activation Methods

There are four ways to enable GPU acceleration:

| Method | Command | Best For |
|--------|---------|----------|
| **CLI** | `python -m cuml.accel script.py` | Running existing scripts |
| **Jupyter** | `%load_ext cuml.accel` | Notebook workflows |
| **Env var** | `CUML_ACCEL_ENABLED=1 python script.py` | Containers, CI/CD |
| **Programmatic** | `cuml.accel.install()` | Fine-grained control |

### CLI Options

| Flag | Description |
|------|-------------|
| `-v` | Info-level logging (show GPU/CPU dispatch) |
| `-vv` | Debug-level logging (detailed diagnostics) |
| `--profile` | Method-level profiling (time per estimator method) |
| `--line-profile` | Line-by-line profiling |
| `--disable-uvm` | Disable Unified Virtual Memory |
| `-m MODULE` | Run a module instead of a script |
| `-c CODE` | Execute a code string |

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `strict` | Raise errors on GPU failures instead of CPU fallback | `False` |
| `disable_uvm` | Disable CUDA managed memory | `False` |
| `log_level` | Logging level: `error`, `warn`, `info`, `debug` | `warn` |

---

## Detailed Usage

### Step 1: Check Your Environment

```bash
python scripts/run_accelerated.py --check-env
```

This reports whether sklearn, cuML, CUDA, and optional libraries are available.

### Step 2: Run an Example

Pick any example and run it with and without acceleration:

```bash
# CPU baseline
python examples/classification.py

# GPU-accelerated (same code, different launcher)
python -m cuml.accel examples/classification.py

# See which estimators ran on GPU
python -m cuml.accel -v examples/classification.py

# Detailed profiling
python -m cuml.accel --profile examples/classification.py
```

### Step 3: Benchmark Performance

The benchmark script runs multiple estimators and reports timing:

```bash
# Default (10k samples)
python -m cuml.accel scripts/benchmark.py

# Larger dataset (where GPU advantages are more visible)
python -m cuml.accel scripts/benchmark.py --n-samples 100000

# Compare CPU vs GPU by running both:
python scripts/benchmark.py --n-samples 100000
python -m cuml.accel scripts/benchmark.py --n-samples 100000
```

### Step 4: Validate Numerical Consistency

Check that GPU results match CPU results within tolerance:

```bash
# Without acceleration (CPU baseline)
python scripts/validate_results.py

# With acceleration (checks proxy status and attributes)
python -m cuml.accel scripts/validate_results.py
```

### Step 5: Use Programmatic Activation

For more control, activate from within your code:

```python
# Must be called BEFORE importing sklearn
import cuml.accel
cuml.accel.install()

# Now all sklearn imports are GPU-accelerated
from sklearn.linear_model import Ridge
model = Ridge(alpha=1.0)
model.fit(X, y)  # Runs on GPU

# Check if a model is GPU-accelerated
print(cuml.accel.is_proxy(model))  # True
```

See `examples/programmatic_activation.py` for a complete example.

### Accelerated Estimators

The following sklearn modules are accelerated:

| sklearn module | Estimators |
|----------------|------------|
| `sklearn.linear_model` | LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression |
| `sklearn.cluster` | KMeans, DBSCAN |
| `sklearn.ensemble` | RandomForestClassifier, RandomForestRegressor |
| `sklearn.decomposition` | PCA, TruncatedSVD |
| `sklearn.manifold` | TSNE |
| `sklearn.neighbors` | NearestNeighbors, KNeighborsClassifier, KNeighborsRegressor |
| `sklearn.svm` | SVC, SVR |
| `sklearn.preprocessing` | StandardScaler, MaxAbsScaler, MinMaxScaler |
| `sklearn.kernel_ridge` | KernelRidge |
| `sklearn.covariance` | — |
| `umap` | UMAP |
| `hdbscan` | HDBSCAN |

Unsupported estimators or parameter combinations automatically fall back to CPU.

### Known Limitations

- Some fitted attributes are not available via GPU (e.g., `rank_`, `singular_` for LinearRegression, `dual_gap_` for ElasticNet)
- Minor numerical differences between GPU and CPU results are expected
- `cuml.accel.install()` must be called before importing the target libraries
- Sparse matrix support varies by estimator

---

## Development

### Running Syntax Checks

```bash
python -m py_compile src/activation/setup.py
python -m py_compile src/profiling/monitor.py
python -m py_compile src/validation/compare.py
```

### Code Style

This project follows standard Python conventions: type hints on function signatures, docstrings with Args/Returns sections, and logging instead of print statements in library code.

---

## References

- [RAPIDS cuML documentation](https://docs.rapids.ai/api/cuml/stable/)
- [cuml.accel accelerator docs](https://docs.rapids.ai/api/cuml/stable/cuml_accel/)
- [cuML GitHub repository](https://github.com/rapidsai/cuml)
- [scikit-learn documentation](https://scikit-learn.org/stable/)

---

## License

Apache License 2.0 — see the [RAPIDS cuML repository](https://github.com/rapidsai/cuml) for details.

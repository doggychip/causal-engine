# causal-engine

Standalone causal inference library for Python. Discovery, identification, estimation, and refutation — all in one package with minimal dependencies.

## Install

```bash
pip install causal-engine
```

Or from source:

```bash
git clone https://github.com/doggychip/causal-engine.git
cd causal-engine
pip install -e ".[dev]"
```

## Quick Start

```python
import numpy as np
import pandas as pd
from causal_engine import (
    CausalGraph, EdgeType,
    BackdoorCriterion,
    CausalEstimand, PropensityScoreMatching,
    BootstrapRefuter,
)

# 1. Build a causal graph
graph = CausalGraph()
graph.add_node("age", description="Patient age")
graph.add_node("treatment", description="Drug treatment")
graph.add_node("recovery", description="Recovery outcome")

graph.add_edge("age", "treatment", EdgeType.CAUSES)
graph.add_edge("age", "recovery", EdgeType.CAUSES)
graph.add_edge("treatment", "recovery", EdgeType.CAUSES)

# 2. Identify: find what to adjust for
criterion = BackdoorCriterion(graph)
adjustment = criterion.find_minimal_adjustment_set("treatment", "recovery")
print(f"Adjust for: {adjustment}")  # {'age'}

# 3. Estimate the causal effect
np.random.seed(42)
n = 1000
age = np.random.normal(50, 10, n)
treatment = (age > 50).astype(float) + np.random.normal(0, 0.3, n)
treatment = (treatment > 0.5).astype(float)
recovery = 2.0 * treatment + 0.5 * age + np.random.normal(0, 1, n)
data = pd.DataFrame({"age": age, "treatment": treatment, "recovery": recovery})

estimand = CausalEstimand(
    treatment="treatment",
    outcome="recovery",
    adjustment_set=adjustment,
)

estimator = PropensityScoreMatching()
estimate = estimator.estimate(data, estimand)
print(f"ATE: {estimate.value:.2f} +/- {estimate.std_error:.2f}")
print(f"95% CI: {estimate.confidence_interval}")

# 4. Refute: is the estimate robust?
refuter = BootstrapRefuter(n_bootstraps=200)
result = refuter.refute(data, estimand, estimator, estimate)
print(f"Robust: {result.passed} (p={result.p_value:.3f})")
```

## Pipeline

causal-engine follows a four-stage pipeline:

```
Discovery → Graph → Identify → Estimate → Refute
```

### Discovery

Find causal relationships from data:

```python
from causal_engine.discovery import granger_causality_test, pc_algorithm

# Granger causality (time series)
f_stat, p_value, best_lag = granger_causality_test(x, y, max_lag=5)

# PC Algorithm (learn graph structure from data)
graph = pc_algorithm(data, variables=["X", "Y", "Z"], alpha=0.05)
```

### Graph

Build and query causal DAGs:

```python
from causal_engine import CausalGraph, EdgeType

graph = CausalGraph()
graph.add_edge("X", "Y", EdgeType.CAUSES)
graph.add_edge("Z", "X", EdgeType.CAUSES)
graph.add_edge("Z", "Y", EdgeType.CAUSES)

# Query
paths = graph.find_causal_paths("X", "Y")
separated = graph.is_d_separated("X", "Y", {"Z"})

# Intervention (do-calculus)
mutilated = graph.do_intervention("X")
```

### Identify

Determine if a causal effect is estimable:

```python
from causal_engine import BackdoorCriterion, InstrumentalVariable

# Backdoor criterion
bd = BackdoorCriterion(graph)
valid = bd.is_valid_adjustment_set("X", "Y", {"Z"})
minimal = bd.find_minimal_adjustment_set("X", "Y")

# Instrumental variables
iv = InstrumentalVariable(graph)
instruments = iv.find_instruments("X", "Y")
```

### Estimate

Compute causal effects with four estimators:

| Estimator | Method | Best for |
|-----------|--------|----------|
| `PropensityScoreMatching` | Nearest-neighbor matching on propensity | Small datasets, interpretability |
| `InverseProbabilityWeighting` | Horvitz-Thompson reweighting | Large datasets, quick estimates |
| `DoublyRobustEstimator` | AIPW (outcome model + propensity) | Robustness to misspecification |
| `DoubleMLEstimator` | Debiased ML with cross-fitting | High-dimensional confounders |

All share the same interface:

```python
estimate = estimator.estimate(data, estimand)
# Returns: CausalEstimate(value, std_error, confidence_interval, p_value, method)
```

### Refute

Test robustness of your estimates:

| Refuter | What it does |
|---------|-------------|
| `PlaceboTreatmentRefuter` | Permutes treatment — effect should vanish |
| `RandomCommonCauseRefuter` | Adds noise confounders — estimate should hold |
| `DataSubsetRefuter` | Re-estimates on random subsets — should be stable |
| `BootstrapRefuter` | Bootstrap confidence intervals — checks variance |

```python
result = refuter.refute(data, estimand, estimator, estimate)
# Returns: RefutationResult(passed, p_value, original_estimate, refuted_estimate)
```

## CLI

```bash
# Run Granger causality test
causal-engine discover granger data.csv --x col1 --y col2 --max-lag 5

# Learn graph structure with PC algorithm
causal-engine discover pc data.csv --alpha 0.05

# Estimate causal effect
causal-engine estimate data.csv --treatment T --outcome Y --adjust Z --method psm
```

## API

### Core Types

```python
EdgeType.CAUSES          # Direct causal relationship
EdgeType.ASSOCIATED      # Correlation (unknown direction)
EdgeType.PREVENTS        # Negative causal relationship

CausalEstimand(treatment, outcome, adjustment_set, estimand_type="ate")
CausalEstimate(value, std_error, confidence_interval, p_value, method)
RefutationResult(passed, p_value, original_estimate, refuted_estimate, method)
```

## Dependencies

- numpy, pandas, scipy, scikit-learn
- No heavy frameworks (no PyTorch, no TensorFlow)
- Python 3.9+

## License

MIT

"""logic-chain: Standalone causal inference library.

Discovery → Graph → Identify → Estimate → Refute → Predict
"""

from .graph.types import EdgeType, EvidenceStrength, CausalEdge, CausalNode
from .graph.causal_graph import CausalGraph
from .identify.backdoor import BackdoorCriterion
from .identify.frontdoor import FrontdoorCriterion
from .identify.iv import InstrumentalVariable
from .estimate.base import CausalEstimand, CausalEstimate
from .estimate.propensity import PropensityScoreMatching, InverseProbabilityWeighting
from .estimate.doubly_robust import DoublyRobustEstimator
from .estimate.dml import DoubleMLEstimator
from .refute.placebo import PlaceboTreatmentRefuter
from .refute.random_common_cause import RandomCommonCauseRefuter
from .refute.data_subset import DataSubsetRefuter
from .refute.bootstrap import BootstrapRefuter
from .predict.types import Observation, Prediction, PropagationConfig
from .predict.predictor import CausalPredictor

__all__ = [
    # Graph
    "EdgeType", "EvidenceStrength", "CausalEdge", "CausalNode", "CausalGraph",
    # Identify
    "BackdoorCriterion", "FrontdoorCriterion", "InstrumentalVariable",
    # Estimate
    "CausalEstimand", "CausalEstimate",
    "PropensityScoreMatching", "InverseProbabilityWeighting",
    "DoublyRobustEstimator", "DoubleMLEstimator",
    # Refute
    "PlaceboTreatmentRefuter", "RandomCommonCauseRefuter",
    "DataSubsetRefuter", "BootstrapRefuter",
    # Predict
    "Observation", "Prediction", "PropagationConfig", "CausalPredictor",
]

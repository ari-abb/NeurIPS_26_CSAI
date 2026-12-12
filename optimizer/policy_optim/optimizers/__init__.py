"""Optimizer package — common protocol + per-method implementations.

Public API:
  • Optimizer (ABC), OptimizerInput, MinibatchExample, MinibatchMetrics, MemoryEntry
  • OptimizerInputLeakError, validate_optimizer_input
  • LABEL_VOCABULARY (locked: ("normal", "g2", "g3", "g4"))
  • DISTINCTIVE_RUBRIC_PHRASES (the runtime leak detector's phrase list)
  • CandidateScore (rich score returned by the runner's ScorePolicyFn)
  • ScorePolicyFn (type alias for the runner-provided judge scorer)
  • OPROOptimizer (canonical per arxiv 2309.03409v3 §5.1)
  • APOMemoryOptimizer (APO with a persistent edit journal)
  • TextGradOptimizer (faithful re-impl of arxiv 2406.07496)

The DSPy-based MIPROv2 and GEPA wrappers live in miprov2_wrap.py and gepa_wrap.py.
"""
from .apo_memory import APOMemoryOptimizer
from .gepa_wrap import GEPAWrapper, build_gepa
from .miprov2_wrap import MIPROv2Wrapper, build_miprov2
from .opro import OPROOptimizer
from .protocol import (
    DISTINCTIVE_RUBRIC_PHRASES,
    LABEL_VOCABULARY,
    CandidateScore,
    MemoryEntry,
    MinibatchExample,
    MinibatchMetrics,
    Optimizer,
    OptimizerInput,
    OptimizerInputLeakError,
    OptimizerVocabularyError,
    ScorePolicyFn,
    validate_label_vocabulary,
    validate_optimizer_input,
)
from .textgrad_opt import TextGradOptimizer

__all__ = [
    "APOMemoryOptimizer",
    "CandidateScore",
    "DISTINCTIVE_RUBRIC_PHRASES",
    "GEPAWrapper",
    "LABEL_VOCABULARY",
    "MIPROv2Wrapper",
    "MemoryEntry",
    "MinibatchExample",
    "MinibatchMetrics",
    "OPROOptimizer",
    "Optimizer",
    "OptimizerInput",
    "OptimizerInputLeakError",
    "OptimizerVocabularyError",
    "ScorePolicyFn",
    "TextGradOptimizer",
    "build_gepa",
    "build_miprov2",
    "validate_label_vocabulary",
    "validate_optimizer_input",
]

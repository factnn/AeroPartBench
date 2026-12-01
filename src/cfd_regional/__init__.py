"""Regional evaluation on a common CFD surface."""
from .api import aggregate, component_masks, score_case, score_npz

__version__ = "0.5.0"
__all__ = ["score_case", "score_npz", "component_masks", "aggregate"]

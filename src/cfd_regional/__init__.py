"""Regional evaluation on a common CFD surface."""
from .api import aggregate, component_masks, score_case

__version__ = "0.4.0"
__all__ = ["score_case", "component_masks", "aggregate"]

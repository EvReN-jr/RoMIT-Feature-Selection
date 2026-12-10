"""RoMIT: feature selection by marginal permutation tests on neighbourhood rough membership."""
from .coding import JenksCoder
from .core import gamma_score, gamma_score_direct
from .selector import RoMIT, benjamini_hochberg, benjamini_yekutieli

__all__ = ["JenksCoder", "RoMIT", "gamma_score", "gamma_score_direct",
           "benjamini_hochberg", "benjamini_yekutieli"]
__version__ = "1.0.0"

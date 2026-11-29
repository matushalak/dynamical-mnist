"""Static digits, evolving intensities. Framework imports are opt-in."""

from .config import Dynamics
from ._core import Sequence
from .data import load_mnist
from .numpy import generate

__all__ = ["Dynamics", "Sequence", "generate", "load_mnist"]
__version__ = "0.5.0"

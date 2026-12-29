"""Read Once, Loop Many (ROLM): attention for looped language models.

It reads the distant context in a few loops, and in all others it updates how much each part of the context matters."""
from rolm.config import ROLM, Step

__all__ = ["ROLM", "Step"]
__version__ = "0.1.0"

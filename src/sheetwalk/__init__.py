"""Follow one papyrus sheet through a scan."""
import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")          # the loops are short: more threads mostly wait for each other
__version__ = "0.1.0"

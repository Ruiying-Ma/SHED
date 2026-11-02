"""SHED (Semantic Hierarchy Extraction for Documents): give agents a document's table of
contents and let them read only the sections they need.

Implements "Robust Hierarchical Structures for Agentic Document Analysis"
(Ma, Lin, Parameswaran; arXiv:2609.33322).
"""
__version__ = "0.1.0"

from .document import Document  # noqa: E402
from .toc import PAPER_PRESETS, TocOptions  # noqa: E402

__all__ = ["Document", "TocOptions", "PAPER_PRESETS", "__version__"]

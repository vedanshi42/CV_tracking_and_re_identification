"""Optional offline vision-language search; never loaded by main.py."""
from .search import SnapshotIndex, VLMQueryController, cosine_rank

__all__ = ["SnapshotIndex", "VLMQueryController", "cosine_rank"]

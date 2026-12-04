"""Optional vision-language indexing and natural-language visual search."""

from .auto_indexer import AutoVLMIndexer, assess_crop_quality, compute_visual_signature
from .search import OpenClipEmbedder, SnapshotIndex, VLMQueryController, cosine_rank

__all__ = [
    "AutoVLMIndexer",
    "OpenClipEmbedder",
    "SnapshotIndex",
    "VLMQueryController",
    "assess_crop_quality",
    "compute_visual_signature",
    "cosine_rank",
]

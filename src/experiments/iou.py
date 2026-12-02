"""Manual IoU and a tiny greedy association experiment."""
from dataclasses import dataclass
from typing import Sequence


def iou(first: Sequence[float], second: Sequence[float]) -> float:
    """Return intersection-over-union for xyxy boxes, or 0 for invalid boxes."""
    ax1, ay1, ax2, ay2 = map(float, first)
    bx1, by1, bx2, by2 = map(float, second)
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return 0.0
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union if union > 0 else 0.0


@dataclass(frozen=True)
class IoUAssociation:
    previous_index: int
    current_index: int
    score: float


def associate_by_iou(previous_boxes, current_boxes, threshold: float = 0.3) -> list[IoUAssociation]:
    """Greedily associate boxes; unlike ByteTrack this has no motion model."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    candidates = sorted(
        (IoUAssociation(i, j, iou(old, new)) for i, old in enumerate(previous_boxes)
         for j, new in enumerate(current_boxes)), key=lambda item: item.score, reverse=True)
    used_previous, used_current, matches = set(), set(), []
    for item in candidates:
        if item.score >= threshold and item.previous_index not in used_previous and item.current_index not in used_current:
            matches.append(item)
            used_previous.add(item.previous_index)
            used_current.add(item.current_index)
    return matches

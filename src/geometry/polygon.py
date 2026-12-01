"""Small geometry helpers for zone membership."""

from typing import Sequence


def bottom_center(bbox: Sequence[float]) -> tuple[float, float]:
    """Return the foot-point `(center_x, y2)` for an xyxy person box."""
    x1, _, x2, y2 = (float(value) for value in bbox)
    return ((x1 + x2) / 2.0, y2)


def point_in_polygon(point: tuple[float, float], polygon: Sequence[Sequence[float]]) -> bool:
    """Return whether a point is inside or on a simple polygon boundary."""
    if len(polygon) < 3:
        raise ValueError("A zone polygon requires at least three points")
    x, y = point
    inside = False
    for index, current in enumerate(polygon):
        previous = polygon[index - 1]
        x1, y1 = float(previous[0]), float(previous[1])
        x2, y2 = float(current[0]), float(current[1])
        if _on_segment(x, y, x1, y1, x2, y2):
            return True
        crosses = (y1 > y) != (y2 > y)
        if crosses:
            intersection_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < intersection_x:
                inside = not inside
    return inside


def _on_segment(x, y, x1, y1, x2, y2) -> bool:
    cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
    if abs(cross) > 1e-6:
        return False
    return min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2)

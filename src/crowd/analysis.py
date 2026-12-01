"""Rule-based occupancy and density classification for zones."""

from dataclasses import dataclass
from typing import Mapping

from src.counting.zone_manager import ZoneOccupancy


@dataclass(frozen=True)
class CrowdStatus:
    zone_id: str
    occupancy: int
    capacity: int | None
    occupancy_percentage: float | None
    density_per_square_meter: float | None
    level: str


class CrowdAnalyzer:
    """Classify current zone occupancy using configurable percentage thresholds."""

    def __init__(self, thresholds: Mapping[str, float] | None = None, hysteresis_percentage: float = 5.0):
        defaults = {"moderate": 50.0, "high": 80.0, "critical": 100.0}
        self.thresholds = {**defaults, **(thresholds or {})}
        self.hysteresis_percentage = float(hysteresis_percentage)
        self._levels: dict[str, str] = {}
        if not 0 <= self.thresholds["moderate"] <= self.thresholds["high"] <= self.thresholds["critical"]:
            raise ValueError("Crowd thresholds must be ordered moderate <= high <= critical")

    def analyze(self, occupancy: ZoneOccupancy) -> CrowdStatus:
        capacity = occupancy.capacity
        percentage = None if capacity is None or capacity <= 0 else occupancy.occupancy / capacity * 100.0
        density = (
            occupancy.occupancy / occupancy.area_square_meters
            if occupancy.area_square_meters is not None and occupancy.area_square_meters > 0
            else None
        )
        level = self._level(percentage, occupancy.zone_id)
        return CrowdStatus(occupancy.zone_id, occupancy.occupancy, capacity, percentage, density, level)

    def _level(self, percentage: float | None, zone_id: str) -> str:
        if percentage is None:
            return "UNKNOWN"
        candidate = "CRITICAL" if percentage >= self.thresholds["critical"] else "HIGH" if percentage >= self.thresholds["high"] else "MODERATE" if percentage >= self.thresholds["moderate"] else "LOW"
        previous = self._levels.get(zone_id)
        order = ["LOW", "MODERATE", "HIGH", "CRITICAL"]
        if previous and order.index(candidate) < order.index(previous):
            boundary = {"MODERATE": self.thresholds["moderate"], "HIGH": self.thresholds["high"], "CRITICAL": self.thresholds["critical"]}[previous]
            if percentage > boundary - self.hysteresis_percentage:
                candidate = previous
        self._levels[zone_id] = candidate
        return candidate

"""Assign active local tracks to configurable camera zones."""

from dataclasses import dataclass
from typing import Mapping, Sequence

from src.geometry.polygon import bottom_center, point_in_polygon
from src.tracking.tracker import TrackedObject


@dataclass(frozen=True)
class Zone:
    zone_id: str
    name: str
    camera_id: str
    polygon: tuple[tuple[float, float], ...]
    capacity: int | None = None
    area_square_meters: float | None = None
    zone_type: str = "general"


@dataclass(frozen=True)
class ZoneOccupancy:
    zone_id: str
    zone_name: str
    camera_id: str
    local_track_ids: tuple[int, ...]
    global_ids: tuple[int, ...]
    occupancy: int
    capacity: int | None
    area_square_meters: float | None
    entered_track_ids: tuple[int, ...] = ()
    exited_track_ids: tuple[int, ...] = ()
    cumulative_entries: int = 0
    cumulative_exits: int = 0


class ZoneManager:
    """Calculate current occupancy and cumulative footfall from tracked foot-points."""

    def __init__(self, zones: Sequence[Zone]):
        self.zones = tuple(zones)
        self._previous_local_ids: dict[str, set[int]] = {}
        self._cumulative_entries: dict[str, int] = {}
        self._cumulative_exits: dict[str, int] = {}
        seen = set()
        for zone in self.zones:
            if zone.zone_id in seen:
                raise ValueError(f"Duplicate zone ID: {zone.zone_id}")
            if len(zone.polygon) < 3:
                raise ValueError(f"Zone {zone.zone_id!r} requires at least three polygon points")
            if zone.capacity is not None and zone.capacity < 0:
                raise ValueError("Zone capacity cannot be negative")
            seen.add(zone.zone_id)

    @classmethod
    def from_config(cls, zone_configs: Sequence[dict]) -> "ZoneManager":
        zones = []
        for config in zone_configs:
            polygon = tuple((float(point[0]), float(point[1])) for point in config.get("polygon", ()))
            zones.append(
                Zone(
                    zone_id=str(config["id"]),
                    name=str(config.get("name", config["id"])),
                    camera_id=str(config["camera_id"]),
                    polygon=polygon,
                    capacity=config.get("capacity"),
                    area_square_meters=config.get("area_square_meters"),
                    zone_type=str(config.get("type", "general")),
                )
            )
        return cls(zones)

    def update(
        self,
        camera_id: str,
        tracks: Sequence[TrackedObject],
        global_ids: Mapping[int, int],
    ) -> list[ZoneOccupancy]:
        reports = []
        for zone in self.zones:
            if zone.camera_id != camera_id:
                continue
            local_ids, assigned_global_ids = set(), set()
            for track in tracks:
                if point_in_polygon(bottom_center(track.bbox), zone.polygon):
                    local_ids.add(track.track_id)
                    global_id = global_ids.get(track.track_id)
                    if global_id is not None:
                        assigned_global_ids.add(global_id)
            previous = self._previous_local_ids.get(zone.zone_id, set())
            entered = tuple(sorted(local_ids - previous))
            exited = tuple(sorted(previous - local_ids))
            self._previous_local_ids[zone.zone_id] = set(local_ids)
            total_entries = self._cumulative_entries.get(zone.zone_id, 0) + len(entered)
            total_exits = self._cumulative_exits.get(zone.zone_id, 0) + len(exited)
            self._cumulative_entries[zone.zone_id] = total_entries
            self._cumulative_exits[zone.zone_id] = total_exits
            reports.append(
                ZoneOccupancy(
                    zone_id=zone.zone_id,
                    zone_name=zone.name,
                    camera_id=zone.camera_id,
                    local_track_ids=tuple(sorted(local_ids)),
                    global_ids=tuple(sorted(assigned_global_ids)),
                    occupancy=len(local_ids),
                    capacity=zone.capacity,
                    area_square_meters=zone.area_square_meters,
                    entered_track_ids=entered,
                    exited_track_ids=exited,
                    cumulative_entries=total_entries,
                    cumulative_exits=total_exits,
                )
            )
        return reports

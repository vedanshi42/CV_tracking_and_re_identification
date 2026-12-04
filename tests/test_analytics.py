"""Deterministic tests for topology, zone occupancy, and crowd status."""

import unittest

from src.counting import ZoneManager
from src.crowd import CrowdAnalyzer
from src.geometry import CameraTopology, bottom_center, point_in_polygon
from src.tracking.tracker import TrackedObject


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.zone_manager = ZoneManager.from_config([
            {
                "id": "lobby",
                "name": "Lobby",
                "camera_id": "camera_a",
                "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]],
                "capacity": 4,
                "area_square_meters": 10.0,
            }
        ])

    def test_bottom_center_and_polygon_boundary(self):
        self.assertEqual(bottom_center((10, 20, 30, 80)), (20.0, 80.0))
        self.assertTrue(point_in_polygon((0, 50), ((0, 0), (100, 0), (100, 100), (0, 100))))
        self.assertFalse(point_in_polygon((101, 50), ((0, 0), (100, 0), (100, 100), (0, 100))))

    def test_zone_occupancy_uses_active_local_tracks_and_optional_global_ids(self):
        tracks = [
            TrackedObject((10, 10, 30, 90), 1, 0.9),
            TrackedObject((110, 10, 130, 90), 2, 0.9),
            TrackedObject((40, 10, 60, 90), 3, 0.9),
        ]
        report = self.zone_manager.update("camera_a", tracks, {1: 8})[0]

        self.assertEqual(report.occupancy, 2)
        self.assertEqual(report.local_track_ids, (1, 3))
        self.assertEqual(report.global_ids, (8,))

    def test_crowd_analysis_handles_capacity_density_and_zero_capacity(self):
        report = self.zone_manager.update(
            "camera_a",
            [TrackedObject((10, 10, 30, 90), 1, 0.9), TrackedObject((40, 10, 60, 90), 2, 0.9)],
            {},
        )[0]
        status = CrowdAnalyzer().analyze(report)
        self.assertEqual(status.level, "MODERATE")
        self.assertEqual(status.occupancy_percentage, 50.0)
        self.assertEqual(status.density_per_square_meter, 0.2)

        no_capacity = self.zone_manager.from_config([
            {"id": "open", "camera_id": "camera_a", "polygon": [[0, 0], [10, 0], [10, 10]]}
        ]).update("camera_a", [], {})[0]
        self.assertEqual(CrowdAnalyzer().analyze(no_capacity).level, "UNKNOWN")

    def test_topology_allows_configured_time_and_rejects_impossible_transition(self):
        topology = CameraTopology([
            {"from_camera": "entrance", "to_camera": "lobby", "min_seconds": 2, "max_seconds": 10}
        ])
        self.assertTrue(topology.validate("entrance", "lobby", 5).allowed)
        self.assertFalse(topology.validate("entrance", "lobby", 20).allowed)
        self.assertTrue(topology.validate("lobby", "parking", 1).allowed)

    def test_zone_tracks_cumulative_entries_and_exits_separately_from_occupancy(self):
        t1 = TrackedObject((10, 10, 30, 90), 1, 0.9)
        t2 = TrackedObject((40, 10, 60, 90), 2, 0.9)
        r1 = self.zone_manager.update("camera_a", [t1], {})[0]
        r2 = self.zone_manager.update("camera_a", [t1, t2], {})[0]
        r3 = self.zone_manager.update("camera_a", [t2], {})[0]

        self.assertEqual(r1.occupancy, 1)
        self.assertEqual((r1.cumulative_entries, r1.cumulative_exits), (1, 0))
        self.assertEqual(r2.occupancy, 2)
        self.assertEqual((r2.cumulative_entries, r2.cumulative_exits), (2, 0))
        self.assertEqual(r3.occupancy, 1)
        self.assertEqual((r3.cumulative_entries, r3.cumulative_exits), (2, 1))


if __name__ == "__main__":
    unittest.main()

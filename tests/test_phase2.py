import json
import unittest
from pathlib import Path
import numpy as np

from src.evaluation.metrics import counting_errors, reid_summary, retrieval_accuracy
from src.experiments.homography import CameraCalibration
from src.experiments.iou import associate_by_iou, iou
from src.vlm.search import SnapshotIndex, VLMQueryController, cosine_rank


class Phase2Tests(unittest.TestCase):
    def test_iou_cases_and_greedy_association(self):
        self.assertEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(iou((0, 0, 1, 1), (2, 2, 3, 3)), 0.0)
        self.assertEqual(iou((0, 0, 0, 4), (0, 0, 2, 2)), 0.0)
        self.assertEqual(len(associate_by_iou([(0, 0, 10, 10)], [(1, 1, 11, 11)], 0.5)), 1)

    def test_homography_maps_known_points_and_rejects_bad_config(self):
        calibration = CameraCalibration("a", ((0, 0), (1, 0), (1, 1), (0, 1)), ((10, 20), (12, 20), (12, 22), (10, 22)))
        self.assertTrue(np.allclose(calibration.transform((0.5, 0.5)), (11, 21)))
        with self.assertRaises(ValueError):
            CameraCalibration("a", ((0, 0),), ((0, 0),)).matrix()

    def test_evaluation_metrics(self):
        self.assertEqual(counting_errors([2, 4], [1, 5])["mae"], 1.0)
        rows = [{"query_id": "q", "candidate_id": "a", "ground_truth_id": "b", "score": 0.1}, {"query_id": "q", "candidate_id": "b", "ground_truth_id": "b", "score": 0.9}]
        self.assertEqual(retrieval_accuracy(rows)["rank_1"], 1.0)
        self.assertEqual(reid_summary([{"global_id": "G1", "ground_truth_id": "G1", "decision": "MATCH"}])["correct_matches"], 1)

    def test_vlm_cache_replaces_same_snapshot_and_ranks(self):
        path = Path("data/.vlm_test_index.json")
        if path.exists(): path.unlink()
        try:
            index = SnapshotIndex(path)
            index.add({"snapshot_path": "a.jpg", "camera_id": "a", "timestamp": 1, "local_track_id": 1, "global_id": 1}, [1, 0])
            index.add({"snapshot_path": "b.jpg", "camera_id": "b", "timestamp": 2, "local_track_id": 2, "global_id": None}, [0, 1])
            index.add({"snapshot_path": "a.jpg", "camera_id": "a", "timestamp": 3, "local_track_id": 1, "global_id": 1}, [1, 0])
            self.assertEqual(len(index.records), 2)
            self.assertTrue(index.contains("a.jpg"))
            self.assertFalse(index.contains("missing.jpg"))
            self.assertEqual(index.search([1, 0])[0]["snapshot_path"], "a.jpg")
            self.assertEqual(cosine_rank([0, 1], index.records)[0]["snapshot_path"], "b.jpg")
        finally:
            if path.exists(): path.unlink()

    def test_vlm_query_controller_does_not_load_model_without_an_index(self):
        controller = VLMQueryController("data/.missing_vlm_index.json")
        results, error = controller.query("blue shirt")
        self.assertEqual(results, [])
        self.assertIn("No VLM index", error)
        self.assertIsNone(controller._embedder)


if __name__ == "__main__":
    unittest.main()
